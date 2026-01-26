import gradio as gr
import requests
import os
import re
import json
import pandas as pd
import tempfile


def audio_func(audio):
    with open(audio, "rb") as file:
        files = {"audio_file": (os.path.basename(audio), file, "audio/mpeg")}
        preds = requests.post("http://api:8000/audio", files=files)

    if preds.status_code == 200:
        preds = json.loads(preds.text)["Answer"]

        result = pd.DataFrame.from_dict(preds["chunks"])
        result["timestamp"] = result["timestamp"].apply(lambda x: f"{int(divmod(x[0], 60)[0])}:{round(divmod(x[0], 60)[1], 1)} - {int(divmod(x[1], 60)[0])}:{round(divmod(x[1], 60)[1], 1)}")
        # result.loc[result.shape[0], "timestamp"] = "Текст для копирования:"
        # result.loc[result.shape[0] + 1, "timestamp"] = f'=ОБЪЕДИНИТЬ(" ";ИСТИНА;B2:B{result.shape[0] + 1})'
        result.rename({"timestamp": "Временной отрезок в минутах: (Начало - Конец)", "text": "Текст на временном отрезке"}, axis=1, inplace=True)

        temp_file = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
        result.to_csv(temp_file.name, index=False, encoding="utf-8-sig", sep=";")

        return result, temp_file.name


def video_func(video):
    with open(video, "rb") as file:
        files = {"video_file": (os.path.basename(video), file, "video/mp4")}
        preds = requests.post("http://api:8000/video", files=files)

    if preds.status_code == 200:
        preds = json.loads(preds.text)["Answer"]

        result = pd.DataFrame.from_dict(preds["chunks"])
        result["timestamp"] = result["timestamp"].apply(lambda x: f"{int(divmod(x[0], 60)[0])}:{round(divmod(x[0], 60)[1], 1)} - {int(divmod(x[1], 60)[0])}:{round(divmod(x[1], 60)[1], 1)}")
        # result.loc[result.shape[0], "timestamp"] = "Текст для копирования:"
        # result.loc[result.shape[0] + 1, "timestamp"] = f'=ОБЪЕДИНИТЬ(" ";ИСТИНА;B2:B{result.shape[0] + 1})'
        result.rename({"timestamp": "Временной отрезок в минутах: (Начало - Конец)", "text": "Текст на временном отрезке"}, axis=1, inplace=True)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               
        temp_file = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
        result.to_csv(temp_file.name, index=False, encoding="utf-8-sig", sep=";")

        return result, temp_file.name   


def save_changes(edited_data):
    text = ""
    
    for line in edited_data["Текст на временном отрезке"]:
        text += "\n" + re.sub(r"\s+", " ", line).strip()

    temp_file = tempfile.NamedTemporaryFile(suffix=".txt", delete=False, mode="w", encoding="utf-8-sig")
    temp_file.write(text)
    temp_file.close()

    return temp_file.name


with gr.Blocks() as demo:
    with gr.Tab(label="Обработка аудио"):
        audio_input = gr.File(file_types=[".mp3"], file_count="single")
        audio_start = gr.Button()
        audio_output = gr.DataFrame(label="Транскрибированное аудио", interactive=True)
        audio_download = gr.DownloadButton(label="Скачать транскрибацию")

        audio_start.click(audio_func, audio_input, [audio_output, audio_download])
        audio_output.change(save_changes, audio_output, audio_download)

    with gr.Tab(label="Обработка видео"):
        video_input = gr.File(file_types=[".mp4"], file_count="single")
        video_start = gr.Button()
        video_output = gr.DataFrame(label="Транскрибированное видео", interactive=True)
        video_download = gr.DownloadButton(label="Скачать транскрибацию")

        video_start.click(video_func, video_input, [video_output, video_download])
        video_output.change(save_changes, video_output, video_download)


demo.launch(server_name="0.0.0.0")
