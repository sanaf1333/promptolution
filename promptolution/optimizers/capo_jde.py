"""Implementation of the CAPO-jDE optimizer."""

import random

from datetime import datetime, timezone
from typing import TYPE_CHECKING, List, Optional, Tuple

from promptolution.optimizers.capo import CAPO
from promptolution.utils.capo_utils import build_few_shot_examples, normalize_few_shot_count
from promptolution.utils.formatting import extract_from_tag
from promptolution.utils.logging import get_logger
from promptolution.utils.prompt import Prompt
from promptolution.utils.templates import CAPO_JDE_TEMPLATE

if TYPE_CHECKING:  # pragma: no cover
    from promptolution.llms.base_llm import BaseLLM
    from promptolution.predictors.base_predictor import BasePredictor
    from promptolution.tasks.base_task import BaseTask
    from promptolution.utils.callbacks import BaseCallback
    from promptolution.utils.config import ExperimentConfig
    from promptolution.utils.test_statistics import TestStatistics

logger = get_logger(__name__)


class CAPOjDE(CAPO):
    """CAPO with a self-adaptive Differential Evolution style search controller."""

    def __init__(
        self,
        predictor: "BasePredictor",
        task: "BaseTask",
        meta_llm: "BaseLLM",
        initial_prompts: Optional[List[str]] = None,
        jde_template: Optional[str] = None,
        jde_tau_f: float = 0.1,
        jde_tau_cr: float = 0.1,
        jde_f_lower: float = 0.1,
        jde_f_upper: float = 0.9,
        fixed_shots: Optional[int] = None,
        crossover_template: Optional[str] = None,
        mutation_template: Optional[str] = None,
        crossovers_per_iter: int = 4,
        upper_shots: int = 5,
        max_n_blocks_eval: int = 10,
        test_statistic: "TestStatistics" = "paired_t_test",
        alpha: float = 0.2,
        length_penalty: float = 0.05,
        check_fs_accuracy: bool = True,
        create_fs_reasoning: bool = True,
        df_few_shots=None,
        callbacks: Optional[List["BaseCallback"]] = None,
        config: Optional["ExperimentConfig"] = None,
    ) -> None:
        self.jde_tau_f = jde_tau_f
        self.jde_tau_cr = jde_tau_cr
        self.jde_f_lower = jde_f_lower
        self.jde_f_upper = jde_f_upper
        self.jde_template_raw = jde_template or CAPO_JDE_TEMPLATE
        super().__init__(
            predictor=predictor,
            task=task,
            meta_llm=meta_llm,
            initial_prompts=initial_prompts,
            crossover_template=crossover_template,
            mutation_template=mutation_template,
            crossovers_per_iter=crossovers_per_iter,
            upper_shots=upper_shots,
            fixed_shots=fixed_shots,
            max_n_blocks_eval=max_n_blocks_eval,
            test_statistic=test_statistic,
            alpha=alpha,
            length_penalty=length_penalty,
            check_fs_accuracy=check_fs_accuracy,
            create_fs_reasoning=create_fs_reasoning,
            df_few_shots=df_few_shots,
            callbacks=callbacks,
            config=config,
        )
        self.jde_template = self._initialize_meta_template(self.jde_template_raw)

    def _pre_optimization_loop(self) -> None:
        super()._pre_optimization_loop()
        self.jde_trace: List[dict] = []
        for prompt in self.prompts:
            self._set_control_params(prompt)

    def _set_control_params(self, prompt: Prompt, f_value: Optional[float] = None, cr_value: Optional[float] = None) -> None:
        """Attach jDE control parameters to a prompt instance."""
        if f_value is None:
            f_value = random.uniform(self.jde_f_lower, self.jde_f_upper)
        if cr_value is None:
            cr_value = random.random()
        prompt.jde_f = f_value
        prompt.jde_cr = cr_value

    def _adapt_control_params(self, prompt: Prompt) -> Tuple[float, float]:
        """Self-adapt DE control parameters in the jDE style."""
        current_f = getattr(prompt, "jde_f", random.uniform(self.jde_f_lower, self.jde_f_upper))
        current_cr = getattr(prompt, "jde_cr", random.random())

        if random.random() < self.jde_tau_f:
            current_f = self.jde_f_lower + random.random() * (self.jde_f_upper - self.jde_f_lower)
        if random.random() < self.jde_tau_cr:
            current_cr = random.random()

        prompt.jde_f = current_f
        prompt.jde_cr = current_cr
        return current_f, current_cr

    def _sample_donors(self, target_idx: int) -> Tuple[Prompt, Prompt, Prompt]:
        """Sample three donors distinct from the target prompt whenever possible."""
        candidate_indices = [idx for idx in range(len(self.prompts)) if idx != target_idx]
        if len(candidate_indices) >= 3:
            selected = random.sample(candidate_indices, 3)
            return tuple(self.prompts[idx] for idx in selected)  # type: ignore[return-value]

        sampled = random.choices(self.prompts, k=3)
        return sampled[0], sampled[1], sampled[2]

    def _build_trial_meta_prompt(self, target: Prompt, a: Prompt, b: Prompt, c: Prompt, f_value: float, cr_value: float) -> str:
        return (
            self.jde_template.replace("<target>", target.instruction)
            .replace("<prompt1>", a.instruction)
            .replace("<prompt2>", b.instruction)
            .replace("<prompt3>", c.instruction)
            .replace("<f>", f"{f_value:.2f}")
            .replace("<cr>", f"{cr_value:.2f}")
        )

    def _build_trial_few_shots(
        self,
        target: Prompt,
        donors: Tuple[Prompt, Prompt, Prompt],
        new_instruction: str,
        f_value: float,
        cr_value: float,
    ) -> List[str]:
        """Mix target and donor few-shot examples using the adapted CR/F values."""
        if self.fixed_shots == 0:
            return []

        target_pool = list(target.few_shots)
        donor_pool = [shot for donor in donors for shot in donor.few_shots]
        random.shuffle(target_pool)
        random.shuffle(donor_pool)

        n_target_keep = min(len(target_pool), int(round((1.0 - cr_value) * len(target_pool))))
        n_donor_take = min(len(donor_pool), max(0, int(round(cr_value * self.upper_shots))))

        mixed = target_pool[:n_target_keep] + donor_pool[:n_donor_take]
        if len(mixed) < self.upper_shots and random.random() < max(0.1, f_value):
            mixed.extend(
                build_few_shot_examples(
                    instruction=new_instruction,
                    num_examples=min(self.upper_shots - len(mixed), 1),
                    optimizer=self,
                )
            )

        random.shuffle(mixed)
        return normalize_few_shot_count(mixed, self, instruction=new_instruction)

    def _step(self) -> List[Prompt]:
        """Generate one DE-style trial prompt per target and select via CAPO racing."""
        meta_prompts: List[str] = []
        trial_context: List[Tuple[Prompt, Tuple[Prompt, Prompt, Prompt], float, float]] = []
        step_idx = len(self.jde_trace) + 1

        for idx, target in enumerate(self.prompts):
            donors = self._sample_donors(idx)
            f_value, cr_value = self._adapt_control_params(target)
            meta_prompts.append(self._build_trial_meta_prompt(target, donors[0], donors[1], donors[2], f_value, cr_value))
            trial_context.append((target, donors, f_value, cr_value))

        child_instructions = self.meta_llm.get_response(meta_prompts)
        trials: List[Prompt] = []
        for response, (target, donors, f_value, cr_value) in zip(child_instructions, trial_context):
            instruction = extract_from_tag(response, "<prompt>", "</prompt>")
            if not instruction.strip():
                instruction = target.instruction

            few_shots = self._build_trial_few_shots(target, donors, instruction, f_value, cr_value)
            trial = Prompt(instruction, few_shots)
            self._set_control_params(trial, f_value=f_value, cr_value=cr_value)
            trials.append(trial)

        if trials:
            self.max_prompt_length = max(
                self.max_prompt_length,
                max(self.token_counter(prompt.construct_prompt()) for prompt in trials),
            )

        combined = self.prompts + trials
        self.prompts, self.scores = self._do_racing(combined, self.population_size)
        selected_prompts = set(self.prompts)
        trial_rows = []
        for target_idx, (target, _, f_value, cr_value) in enumerate(trial_context):
            trial = trials[target_idx]
            trial_rows.append(
                {
                    "target_index": target_idx,
                    "target_instruction": target.instruction,
                    "trial_instruction": trial.instruction,
                    "f": round(f_value, 4),
                    "cr": round(cr_value, 4),
                    "target_few_shots": len(target.few_shots),
                    "trial_few_shots": len(trial.few_shots),
                    "accepted": trial in selected_prompts,
                }
            )

        trace_row = {
            "step": step_idx,
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            "best_score": float(self.scores[0]) if self.scores else None,
            "best_prompt": self.prompts[0].instruction if self.prompts else "",
            "accepted_trials": sum(1 for row in trial_rows if row["accepted"]),
            "trials": trial_rows,
        }
        self.jde_trace.append(trace_row)
        logger.info(
            "CAPO-jDE step %s finished: best_score=%s accepted_trials=%s",
            step_idx,
            trace_row["best_score"],
            trace_row["accepted_trials"],
        )
        return self.prompts
