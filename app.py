from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import gradio as gr
import librosa
import numpy as np
import torch
import torch.nn as nn

try:
    import static_ffmpeg

    static_ffmpeg.add_paths()
except ImportError:
    pass


ROOT = Path(__file__).resolve().parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ATTENDANCE_FILE = ROOT / "attendance.csv"


def read_json(name: str):
    with (ROOT / name).open("r", encoding="utf-8") as file:
        return json.load(file)


CONFIG = read_json("config.json")
SPEAKER_INFO = read_json("speaker_info.json")
IDX_TO_SPEAKER = {int(key): value for key, value in read_json("idx_to_speaker.json").items()}
REGISTERED_SPEAKERS = [
    [speaker, info["student_id"], info["name"], info["class"]]
    for speaker, info in SPEAKER_INFO.items()
]


class AttentionLayer(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attention = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        weights = torch.softmax(self.attention(x), dim=1)
        return torch.sum(weights * x, dim=1)


class VoiceAttendanceModel(nn.Module):
    def __init__(self):
        super().__init__()
        hidden_size = CONFIG["hidden_size"]
        self.gru = nn.GRU(
            input_size=CONFIG["input_size"],
            hidden_size=hidden_size,
            num_layers=CONFIG["num_layers"],
            batch_first=True,
            bidirectional=True,
            dropout=CONFIG["dropout"] if CONFIG["num_layers"] > 1 else 0,
        )
        self.attention = AttentionLayer(hidden_size * 2)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 256),
            nn.ReLU(),
            nn.Dropout(CONFIG["dropout"]),
            nn.Linear(256, CONFIG["num_classes"]),
        )

    def forward(self, x):
        output, _ = self.gru(x)
        return self.classifier(self.attention(output))


def load_model():
    model = VoiceAttendanceModel().to(DEVICE)
    checkpoint = torch.load(
        ROOT / "best_voice_attendance_model.pth", map_location=DEVICE, weights_only=False
    )
    state = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state)
    model.eval()
    return model


MODEL = load_model()


def extract_features(audio_path: str):
    y, _ = librosa.load(audio_path, sr=CONFIG["sample_rate"], mono=True)
    y = np.nan_to_num(y).astype(np.float32)
    if len(y) < int(CONFIG["sample_rate"] * 0.5):
        raise ValueError("Audio quá ngắn. Hãy nói ít nhất 1–2 giây.")
    y = np.append(y[0], y[1:] - CONFIG["pre_emphasis_alpha"] * y[:-1])
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=CONFIG["sample_rate"],
        n_mfcc=CONFIG["n_mfcc"],
        n_fft=CONFIG["n_fft"],
        win_length=CONFIG["win_length"],
        hop_length=CONFIG["hop_length"],
        n_mels=CONFIG["n_mels"],
        window="hamming",
    )
    feature = np.concatenate(
        [mfcc, librosa.feature.delta(mfcc), librosa.feature.delta(mfcc, order=2)], axis=0
    ).T
    feature = (feature - feature.mean(axis=0, keepdims=True)) / (
        feature.std(axis=0, keepdims=True) + 1e-6
    )
    max_frames = CONFIG["max_frames"]
    if len(feature) > max_frames:
        start = (len(feature) - max_frames) // 2
        feature = feature[start : start + max_frames]
    else:
        feature = np.pad(feature, ((0, max_frames - len(feature)), (0, 0)))
    return torch.tensor(feature, dtype=torch.float32).unsqueeze(0).to(DEVICE)


def attendance_rows():
    if not ATTENDANCE_FILE.exists():
        return []
    with ATTENDANCE_FILE.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.reader(file))[1:]


def mark_attendance(audio_path, threshold):
    if not audio_path:
        raise gr.Error("Bạn cần ghi âm hoặc tải một file audio trước.")
    try:
        features = extract_features(audio_path)
        with torch.inference_mode():
            probabilities = torch.softmax(MODEL(features), dim=1)[0]
        confidence, class_index = torch.max(probabilities, dim=0)
        confidence = float(confidence.cpu())
        speaker = IDX_TO_SPEAKER[int(class_index.cpu())]
    except Exception as error:
        raise gr.Error(f"Không thể xử lý audio: {error}") from error

    top_values, top_indices = torch.topk(probabilities, k=min(3, len(probabilities)))
    top3 = {
        f"{IDX_TO_SPEAKER[int(idx)]} · {SPEAKER_INFO[IDX_TO_SPEAKER[int(idx)]]['name']}": float(value)
        for value, idx in zip(top_values.cpu(), top_indices.cpu())
    }

    if confidence < threshold:
        result = (
            "<div style='padding:22px;border-radius:18px;border:2px solid #f97316;"
            "background:#ffedd5;color:#431407;display:flex;flex-direction:column;gap:8px'>"
            "<span style='font-size:13px;font-weight:800;letter-spacing:.08em;color:#9a3412'>"
            "KHÔNG XÁC ĐỊNH</span>"
            "<strong style='font-size:24px;color:#431407'>Người nói chưa đăng ký</strong>"
            f"<small style='font-size:15px;color:#7c2d12'>Độ tin cậy {confidence:.1%}</small></div>"
        )
        return result, top3, attendance_rows(), gr.DownloadButton(visible=ATTENDANCE_FILE.exists())

    info = SPEAKER_INFO[speaker]
    now = datetime.now()
    existing = attendance_rows()
    already_marked = any(row[1] == info["student_id"] and row[4] == now.strftime("%d/%m/%Y") for row in existing)
    status = "Đã điểm danh trước đó" if already_marked else "Điểm danh thành công"

    if not already_marked:
        new_file = not ATTENDANCE_FILE.exists()
        with ATTENDANCE_FILE.open("a", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file)
            if new_file:
                writer.writerow(["Họ tên", "Mã sinh viên", "Lớp", "Thời gian", "Ngày", "Độ tin cậy"])
            writer.writerow([
                info["name"], info["student_id"], info["class"], now.strftime("%H:%M:%S"),
                now.strftime("%d/%m/%Y"), f"{confidence:.2%}"
            ])

    result = (
        "<div style='padding:22px;border-radius:18px;border:2px solid #22c55e;"
        "background:#dcfce7;color:#052e16;display:flex;flex-direction:column;gap:8px'>"
        "<span style='font-size:13px;font-weight:800;letter-spacing:.08em;color:#166534'>✓ "
        + status.upper()
        + "</span>"
        f"<strong style='font-size:24px;color:#052e16'>{info['name']}</strong>"
        f"<small style='font-size:15px;color:#14532d'>Mã giọng: {speaker} · "
        f"{info['student_id']} · {info['class']} · Tin cậy {confidence:.1%}</small></div>"
    )
    return result, top3, attendance_rows(), gr.DownloadButton(value=str(ATTENDANCE_FILE), visible=True)


def refresh_table():
    return attendance_rows(), gr.DownloadButton(
        value=str(ATTENDANCE_FILE) if ATTENDANCE_FILE.exists() else None,
        visible=ATTENDANCE_FILE.exists(),
    )


CSS = """
.gradio-container {max-width: 1120px !important; margin: auto !important; font-family: Inter, sans-serif;}
.hero {padding: 28px; border-radius: 22px; color: white; background: linear-gradient(120deg,#172554,#2563eb); margin-bottom:18px}
.hero h1 {margin:0 0 6px;font-size:32px}.hero p{margin:0;opacity:.82}
.result {padding:22px;border-radius:18px;display:flex;flex-direction:column;gap:7px;border:1px solid #cbd5e1 !important;background:#f8fafc !important;color:#0f172a !important}
.result span{font-size:12px;font-weight:800;letter-spacing:.08em;color:inherit !important}
.result strong{font-size:24px;color:inherit !important}
.result small{font-size:14px;color:inherit !important;opacity:1 !important}
.result.success{background:#dcfce7 !important;border-color:#22c55e !important;color:#14532d !important}
.result.unknown{background:#ffedd5 !important;border-color:#f97316 !important;color:#7c2d12 !important}
.footer{text-align:center;color:#64748b;font-size:12px;margin-top:20px}
"""

with gr.Blocks(title="VoiceCheck — Điểm danh bằng giọng nói", css=CSS, theme=gr.themes.Soft()) as demo:
    gr.HTML("<div class='hero'><h1>VoiceCheck</h1><p>Điểm danh thông minh bằng nhận diện giọng nói · 80 người dùng đã đăng ký</p></div>")
    with gr.Tabs():
        with gr.Tab("Điểm danh"):
            with gr.Row(equal_height=True):
                with gr.Column(scale=6):
                    gr.Markdown("### Thu giọng nói\nGhi âm khoảng 2–4 giây trong môi trường yên tĩnh, hoặc tải file có sẵn.")
                    audio = gr.Audio(
                        sources=["microphone", "upload"],
                        type="filepath",
                        format="wav",
                        label="Giọng nói",
                        show_download_button=True,
                    )
                    threshold = gr.Slider(0.5, 0.95, value=0.75, step=0.05, label="Ngưỡng nhận diện người lạ")
                    submit = gr.Button("Nhận diện & điểm danh", variant="primary", size="lg")
                with gr.Column(scale=5):
                    result = gr.HTML(
                        "<div style='padding:22px;border-radius:18px;border:2px solid #cbd5e1;"
                        "background:#f8fafc;color:#0f172a;display:flex;flex-direction:column;gap:8px'>"
                        "<strong style='font-size:24px;color:#0f172a'>Chưa có kết quả</strong>"
                        "<small style='font-size:15px;color:#334155'>Kết quả nhận diện sẽ xuất hiện tại đây.</small></div>"
                    )
                    scores = gr.Label(label="3 dự đoán gần nhất", num_top_classes=3)
            gr.Markdown("### Danh sách điểm danh hôm nay")
            table = gr.Dataframe(
                headers=["Họ tên", "Mã sinh viên", "Lớp", "Thời gian", "Ngày", "Độ tin cậy"],
                value=attendance_rows(), interactive=False, wrap=True,
            )
            with gr.Row():
                refresh = gr.Button("Làm mới danh sách")
                download = gr.DownloadButton("Tải file CSV", visible=ATTENDANCE_FILE.exists())
        with gr.Tab("Thông tin mô hình"):
            gr.Markdown(f"""### BiGRU + Attention

- Đầu vào: audio mono **{CONFIG['sample_rate']:,} Hz**, MFCC + delta + delta²
- Kích thước đặc trưng: **{CONFIG['max_frames']} × {CONFIG['input_size']}**
- Số lớp nhận diện: **{CONFIG['num_classes']} người nói**
- Hidden size: **{CONFIG['hidden_size']}**, số tầng GRU: **{CONFIG['num_layers']}**
- Validation accuracy cuối quá trình train: khoảng **98.9%**

Ngưỡng mặc định 75% là giá trị khởi đầu cho demo. Nên hiệu chỉnh bằng tập known/unknown thực tế trước khi triển khai chính thức.
""")
        with gr.Tab("Danh sách người nói"):
            gr.Markdown(
                "### Bảng đối chiếu để test\n"
                "Dùng cột **Mã giọng VCTK** để biết file của người nào. "
                "Ví dụ: `p226` là Student 001, `p255` là Student 020."
            )
            gr.Dataframe(
                headers=["Mã giọng VCTK", "Mã sinh viên", "Tên hiển thị", "Lớp"],
                value=REGISTERED_SPEAKERS,
                interactive=False,
                wrap=True,
                max_height=520,
            )
    gr.HTML("<div class='footer'>VoiceCheck · Dữ liệu được lưu cục bộ trong attendance.csv</div>")

    submit.click(mark_attendance, [audio, threshold], [result, scores, table, download])
    refresh.click(refresh_table, outputs=[table, download])


if __name__ == "__main__":
    demo.launch(inbrowser=True)
