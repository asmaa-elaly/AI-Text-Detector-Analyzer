
import gradio as gr

from src import TextAnalyzer


analyzer = TextAnalyzer()


def analyze_text(text):

    result = analyzer.analyze(text)

    if "error" in result:

        return (
            result["error"],
            "",
            "",
            [],
            [],
            ""
        )

    sentiment = result["sentiment"]

    sentiment_text = (
        f"{sentiment['prediction']} "
        f"({sentiment['confidence']:.2%})"
    )

    emotion = result["emotion"]

    emotion_text = (
        f"{emotion['prediction']} "
        f"({emotion['confidence']:.2%})"
    )

    topic = result["topic"]["prediction"]

    return (
        sentiment_text,
        emotion_text,
        topic,
        result["entities"],
        result["keywords"],
        result["summary"]
    )


with gr.Blocks(
    title="AI Text Detector & Analyzer"
) as demo:

    gr.Markdown(
        """
        # 🤖 AI Text Detector & Analyzer

        Analyze text using multiple NLP & Transformer models.

        **Sentiment • Emotion • Topic • NER • Keywords • Summarization**
        """
    )

    text_input = gr.Textbox(
        label="📝 Input Text",
        placeholder="Enter or paste your text here...",
        lines=10
    )

    analyze_button = gr.Button(
        "🔍 Analyze Text",
        variant="primary"
    )

    with gr.Row():

        sentiment_output = gr.Textbox(
            label="❤️ Sentiment"
        )

        emotion_output = gr.Textbox(
            label="😊 Emotion"
        )

        topic_output = gr.Textbox(
            label="🏷️ Topic"
        )

    with gr.Row():

        entities_output = gr.JSON(
            label="🔎 Named Entities"
        )

        keywords_output = gr.JSON(
            label="🔑 Keywords"
        )

    summary_output = gr.Textbox(
        label="📄 Summary",
        lines=5
    )

    gr.Examples(
        examples=[
            [
                "Artificial intelligence is transforming healthcare."
            ],
            [
                "I am extremely happy because I got my dream job."
            ],
            [
                "The football team won the championship."
            ],
            [
                "Microsoft announced a new investment in AI."
            ]
        ],
        inputs=text_input
    )

    analyze_button.click(
        fn=analyze_text,
        inputs=text_input,
        outputs=[
            sentiment_output,
            emotion_output,
            topic_output,
            entities_output,
            keywords_output,
            summary_output
        ]
    )


if __name__ == "__main__":
    demo.launch()
