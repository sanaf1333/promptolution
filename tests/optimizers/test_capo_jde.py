from promptolution.optimizers.capo_jde import CAPOjDE
from promptolution.utils.prompt import Prompt


def test_capo_jde_initialization(mock_meta_llm, mock_predictor, initial_prompts, mock_task, mock_df):
    optimizer = CAPOjDE(
        predictor=mock_predictor,
        task=mock_task,
        meta_llm=mock_meta_llm,
        initial_prompts=initial_prompts,
        df_few_shots=mock_df,
        fixed_shots=4,
    )

    optimizer._pre_optimization_loop()

    assert len(optimizer.prompts) == len(initial_prompts)
    assert all(hasattr(prompt, "jde_f") for prompt in optimizer.prompts)
    assert all(hasattr(prompt, "jde_cr") for prompt in optimizer.prompts)
    assert all(len(prompt.few_shots) == 4 for prompt in optimizer.prompts)


def test_capo_jde_step(mock_meta_llm, mock_predictor, initial_prompts, mock_task, mock_df):
    optimizer = CAPOjDE(
        predictor=mock_predictor,
        task=mock_task,
        meta_llm=mock_meta_llm,
        initial_prompts=initial_prompts,
        df_few_shots=mock_df,
        fixed_shots=0,
    )
    optimizer._pre_optimization_loop()

    result = optimizer._step()

    assert len(result) == len(initial_prompts)
    assert all(isinstance(prompt, Prompt) for prompt in result)
    assert all(hasattr(prompt, "jde_f") for prompt in result)
    assert all(hasattr(prompt, "jde_cr") for prompt in result)
    assert all(len(prompt.few_shots) == 0 for prompt in result)
