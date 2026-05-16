import numpy as np

from promptolution.helpers import FirstOccurrencePredictor, MarkerBasedPredictor


def test_first_occurrence_classifier(mock_downstream_llm, mock_df):
    """Test the FirstOccurrencePredictor."""
    # Create classifier
    classifier = FirstOccurrencePredictor(llm=mock_downstream_llm, classes=mock_df["y"].values)

    # Test with multiple inputs
    xs = ["I love this product!", "I hate this product!", "This product is okay.", "ja ne"]
    prompts = ["Classify:"] * len(xs)

    # Make predictions
    predictions, _ = classifier.predict(prompts, xs)

    # Verify shape and content
    assert len(predictions) == 4
    assert predictions[0] == "negative"
    assert predictions[1] == "positive"
    assert predictions[2] == "positive"
    assert predictions[3] == "positive"


def test_marker_based_classifier(mock_downstream_llm, mock_df):
    """Test the MarkerBasedPredictor."""
    # Create classifier
    classifier = MarkerBasedPredictor(
        llm=mock_downstream_llm,
        classes=mock_df["y"].values,
        begin_marker="<final_answer>",
        end_marker="</final_answer>",
    )

    # Test with multiple inputs
    xs = np.array(["I love this product!", "I hate this product!", "This product is okay."])
    prompts = ["Classify:"] * len(xs)

    # Make predictions
    predictions, _ = classifier.predict(prompts, xs)

    # Verify shape and content
    assert len(predictions) == 3
    assert predictions[0] == "positive"
    assert predictions[1] == "negative"
    assert predictions[2] == "neutral"

    # Test with invalid class label
    invalid_input = np.array(["Broken item"] * len(prompts))
    invalid_predictions, _ = classifier.predict(prompts, invalid_input)

    # Should default to first class if invalid
    assert invalid_predictions[0] == "positive"


def test_marker_based_without_classes(mock_downstream_llm):
    """Test MarkerBasedPredictor without predefined classes."""
    # Create classifier without classes
    predictor = MarkerBasedPredictor(
        llm=mock_downstream_llm,
        classes=None,  # No class restrictions
        begin_marker="<final_answer>",
        end_marker="</final_answer>",
    )

    # Test with multiple inputs
    xs = np.array(["I love this product!", "Broken item", "Cant complain", "I dont know"])
    prompts = ["Classify:"] * len(xs)

    # Make predictions
    predictions, _ = predictor.predict(prompts, xs)

    # Verify shape and content - should accept any value between markers
    assert len(predictions) == 4
    assert predictions[0] == "positive"
    assert predictions[1] == "negative"
    assert predictions[2] == "neutral"
    assert predictions[3] == "i dont know"


def test_multiple_prompts_with_classifiers(mock_downstream_llm, mock_df):
    """Test using multiple prompts with classifiers."""
    # Create classifier
    classifier = FirstOccurrencePredictor(llm=mock_downstream_llm, classes=mock_df["y"].values)

    # Test with multiple prompts
    prompts = ["Classify:", "Classify:", "Rate:", "Rate:"]
    xs = np.array(["I love this product!", "I hate this product!"] * 2)

    # Make predictions
    predictions, _ = classifier.predict(prompts, xs)

    # Verify shape and content
    assert len(predictions) == 4
    assert predictions[0] == "negative"
    assert predictions[1] == "positive"
    assert predictions[2] == "positive"
    assert predictions[3] == "positive"


def test_sequence_return_with_classifiers(mock_downstream_llm, mock_df):
    """Test return_seq parameter with classifiers."""
    # Create classifier
    classifier = MarkerBasedPredictor(llm=mock_downstream_llm, classes=mock_df["y"].values)

    # Test with return_seq=True
    prompts = ["Classify:"]
    xs = np.array(["I love this product!"])

    # Make predictions with sequences
    predictions, sequences = classifier.predict(prompts, xs)

    # Verify predictions
    assert len(predictions) == 1
    assert predictions[0] == "positive"

    # Verify sequences
    assert len(sequences) == 1
    assert "I love this product!" in sequences[0]


def test_first_occurrence_normalizes_class_labels(mock_downstream_llm):
    """FirstOccurrencePredictor should normalize labels instead of requiring lowercase-only input."""
    predictor = FirstOccurrencePredictor(llm=mock_downstream_llm, classes=["Positive", "No Emotion", "3"])
    assert predictor.classes == ["positive", "no emotion", "3"]


def test_first_occurrence_handles_multiword_and_numeric_labels(mock_downstream_llm):
    """The extractor should handle multiword labels like 'no emotion' and numeric labels."""
    predictor = FirstOccurrencePredictor(llm=mock_downstream_llm, classes=["emotion", "no emotion", "1", "2"])

    preds = predictor._extract_preds(
        [
            "no emotion",
            "The correct label is no emotion.",
            "2",
            "Answer: 1",
        ]
    )

    assert preds == ["no emotion", "no emotion", "2", "1"]


def test_marker_based_missing_markers(mock_downstream_llm):
    """Test MarkerBasedPredictor behavior when markers are missing."""
    classifier = MarkerBasedPredictor(llm=mock_downstream_llm, classes=["will", "not", "be", "used"])

    # When markers are missing, it should default to first class
    prompts = ["Classify:"]
    xs = ["Missing markers"]
    preds, _ = classifier.predict(prompts, xs)

    assert preds[0] == "will"  # Should default to first class
