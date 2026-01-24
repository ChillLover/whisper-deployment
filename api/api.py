import os
import json
import shutil
from fastapi import FastAPI, File, UploadFile
from pydantic import BaseModel, Field
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
from moviepy import VideoFileClip
import pandas as pd
from typing import Tuple, List
import uuid


app = FastAPI()

class Chunk(BaseModel):
    timestamp: Tuple[float, float]
    text: str


class AudioResult(BaseModel):
    text: str
    chunks: List[Chunk]


device = "cuda:0" if torch.cuda.is_available() else "cpu"
torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
model_id = "openai/whisper-large-v3"

model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=torch_dtype, low_cpu_mem_usage=True, use_safetensors=True)
model.to(device)

processor = AutoProcessor.from_pretrained(model_id)

pipe = pipeline(
    "automatic-speech-recognition",
    model=model,
    tokenizer=processor.tokenizer,
    feature_extractor=processor.feature_extractor,
    dtype=torch_dtype,
    device=device,
    generate_kwargs={"language": "russian", "task": "transcribe"},
)


@app.post("/audio")
async def audio(audio_file: UploadFile=File(...)):
    temp_location = f"temp_audio_{uuid.uuid4()}.mp3"

    with open(temp_location, "wb") as buffer:
        shutil.copyfileobj(audio_file.file, buffer)
    
    result = pipe(temp_location, return_timestamps=True)

    os.remove(temp_location)

    return {"Answer": AudioResult(**result)}


@app.post("/video")
async def video(video_file: UploadFile=File(...)):
    temp_location = f"temp_video_{uuid.uuid4()}.mp4"

    with open(temp_location, "wb") as buffer:
        shutil.copyfileobj(video_file.file, buffer)
    
    clip = VideoFileClip(temp_location)
    audio = clip.audio
    audio_path = f"temp_audio_{uuid.uuid4()}.mp3"
    audio.write_audiofile(audio_path)

    audio.close()
    clip.close()

    result = pipe(audio_path, return_timestamps=True)

    os.remove(audio_path)
    os.remove(temp_location)

    return {"Answer": AudioResult(**result)}
