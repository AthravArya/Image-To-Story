import logging #to keep track what is happening in the app
import os# for file paths and os operations
import uuid# to generate unique filenames.
from pathlib import Path# cleaner way to handle file/folder
from typing import Any# used for type hinting(flexible return type)
from flask import Flask, jsonify, render_template, request# web framework,send json responses,load html pages, get user input
from werkzeug.datastructures import FileStorage#handle uploaded files
from werkzeug.exceptions import BadRequest, InternalServerError# bad request user mistake, server issue.

from transformers import pipeline# to load hugging facemodels
from gtts import gTTS# convert texty to speech
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import HuggingFacePipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


logger.info("Loading caption model...")
image_to_text = pipeline("image-to-text", model="ydshieh/vit-gpt2-coco-en")

logger.info("Loading text-generation model...")
text_gen_pipeline = pipeline(
    "text-generation",
    model="gpt2",
    max_new_tokens=200,
    min_new_tokens=80,
    do_sample=True,              # FIX: required for temperature to have any effect
    temperature=0.8,
    repetition_penalty=1.5,
    no_repeat_ngram_size=3,
    return_full_text=False,      # FIX: only return the newly generated text, not prompt+text
)

llm = HuggingFacePipeline(pipeline=text_gen_pipeline)

prompt = PromptTemplate(
    input_variables=["scenario"],
    template="""
You are a creative storyteller.

Write a meaningful story of at least 5-6 sentences based on:
{scenario}

Rules:
- Do not repeat words or phrases
- Make it natural and engaging
- Do not include instructions

Story:
"""
)

# This is the actual LangChain pipeline: prompt -> llm -> parser
chain = prompt | llm | StrOutputParser()


def generate_caption(image_path: str) -> str:
    result = image_to_text(image_path)
    return result[0]["generated_text"].strip()


def generate_story(caption: str) -> str:
    story = chain.invoke({"scenario": caption})
    return story.strip()


def generate_audio(text: str) -> str:
    Path("static/audio").mkdir(parents=True, exist_ok=True)
    filename = os.path.join("static/audio", f"{uuid.uuid4().hex}.mp3")
    gTTS(text).save(filename)
    return filename


app = Flask(__name__)

Path("uploads").mkdir(parents=True, exist_ok=True)
Path("static/audio").mkdir(parents=True, exist_ok=True)


@app.get("/")
def home():
    return render_template("index.html")


@app.get("/result")
def result_page():
    return render_template("result.html")


@app.post("/generate")
def generate():
    file: FileStorage | None = request.files.get("image")
    if not file or file.filename == "":
        raise BadRequest("No image file provided.")

    ext = Path(file.filename).suffix.lstrip(".").lower()
    if ext not in {"jpg", "jpeg", "png", "webp", "gif"}:
        raise BadRequest("Unsupported file type.Allowed:jpg,jpeg,png,webp,gif")

    safe_name = f"{uuid.uuid4().hex}.{ext}"
    image_path = os.path.join("uploads", safe_name)
    file.save(image_path)
    logger.info("Image saved:%s", image_path)

    try:
        caption = generate_caption(image_path)
        story = generate_story(caption)
        audio_path = generate_audio(story)               # keep original
        audio_url = "/" + audio_path.replace("\\", "/")  # FIX only here
    except Exception as exc:
        logger.exception("Pipeline error: %s", exc)
        raise InternalServerError("Generation pipeline failed.") from exc

    return jsonify({
        "caption": caption,
        "story": story,
        "audio_url": audio_url,
    })


@app.errorhandler(BadRequest)
def bad_request(exc: BadRequest) -> tuple[Any, int]:
    return jsonify({"error": exc.description}), 400


@app.errorhandler(InternalServerError)
def server_error(exc: InternalServerError) -> tuple[Any, int]:
    return jsonify({"error": exc.description}), 500


@app.errorhandler(Exception)
def unhandled_error(exc: Exception) -> tuple[Any, int]:
    logger.exception("Unhandled error: %s", exc)
    return jsonify({"error": "Something went wrong on the server."}), 500


if __name__ == "__main__":
    print("\n Flask app starting -> open this exact URL in your browser:")
    print("   http://127.0.0.1:5000/\n")
    app.run(host="127.0.0.1", port=5000, debug=True)
