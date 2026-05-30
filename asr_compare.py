"""
中文对话 ASR 对比分析 —— 方言·口音·说话人分离
==================================================
1. 自动将 AAC 录音转为单声道 WAV (解决立体声问题)
2. 调用阿里云百炼 Paraformer 实时语音识别
3. 对比原文和识别结果，计算准确率
4. 导出 CSV 对比表

使用方法:
  pip install dashscope
  python asr_compare.py
"""

import os
import csv
import re
import sys
import subprocess
import time

# ============================================================
# TODO: 在这里填你的 API Key
# 去 https://dashscope.aliyun.com 或 https://bailian.console.aliyun.com 获取
# ============================================================
DASHSCOPE_API_KEY = "sk-your-api-key-here"  # 去 https://bailian.console.aliyun.com 免费获取

# ============================================================
# 对话原文
# ============================================================
DIALOGUE_STANDARD = """男：今天晚上想吃啥子？
女：火锅嘛，好久没吃了。
男：那我去买点火锅底料，你想吃啥子菜？
女：毛肚、牛肉，再买点藕。
男：行，解放碑那家店不晓得还开起没得。
女：开起的，我昨天路过还看到的。"""

DIALOGUE_DIALECT = """男：今晚上吃啥子？
女：吃火锅噻，好久没整了。
男：那我去买火锅底料，你想吃啥子？
女：毛肚、牛肉，再整点藕。
男：要得，解放碑那家不晓得还开没开。
女：开起的，我昨天过路还看到的。"""

SAMPLES = {
    "a_standard_mandarin": {"label": "A-标准普通话", "desc": "两人用播音腔，字正腔圆", "truth": DIALOGUE_STANDARD},
    "b_natural_accent": {"label": "B-自然口音", "desc": "正常日常对话，带轻微川渝口音", "truth": DIALOGUE_STANDARD},
    "c_heavy_accent": {"label": "C-加重方言口音", "desc": "川渝口音拉满，方言词汇加重", "truth": DIALOGUE_STANDARD},
    "d_fast_speech": {"label": "D-快速对话", "desc": "抢话、吞字、语速快", "truth": DIALOGUE_STANDARD},
    "e_noisy": {"label": "E-背景噪音", "desc": "开电视或风扇录制", "truth": DIALOGUE_STANDARD},
    "f_dialect": {"label": "F-纯方言", "desc": "全程四川话/重庆话", "truth": DIALOGUE_DIALECT},
}

# ============================================================
# 寻找 ffmpeg
# ============================================================
def find_ffmpeg():
    """查找 ffmpeg 二进制文件"""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        pass
    # Fallback: check PATH
    for cmd in ["ffmpeg", "ffmpeg.exe"]:
        try:
            result = subprocess.run(["where", cmd], capture_output=True, text=True)
            if result.returncode == 0:
                return result.stdout.strip().split("\n")[0]
        except:
            pass
    return None

# ============================================================
# 音频转换：立体声 AAC → 单声道 WAV
# ============================================================
def convert_to_mono_wav(ffmpeg_path, audio_dir):
    """将所有 AAC 文件转为 16kHz 单声道 WAV"""
    mono_dir = os.path.join(audio_dir, "mono")
    os.makedirs(mono_dir, exist_ok=True)

    converted = {}
    for f in sorted(os.listdir(audio_dir)):
        base, ext = os.path.splitext(f)
        ext = ext.lower()
        if ext in [".aac", ".mp3", ".m4a", ".wav"]:
            in_path = os.path.join(audio_dir, f)
            out_name = base + "_mono.wav"
            out_path = os.path.join(mono_dir, out_name)

            # Skip if already converted
            if os.path.exists(out_path):
                converted[base] = out_path
                continue

            cmd = [ffmpeg_path, "-y", "-i", in_path, "-ac", "1", "-ar", "16000", out_path]
            subprocess.run(cmd, capture_output=True, timeout=30)
            if os.path.exists(out_path):
                converted[base] = out_path

    return converted

# ============================================================
# 语音识别
# ============================================================
def transcribe(api_key, audio_path):
    """调用百炼 Paraformer 实时语音识别"""
    import dashscope
    from dashscope.audio.asr import Recognition

    dashscope.api_key = api_key

    recognition = Recognition(
        model="paraformer-realtime-v2",
        format="wav",
        sample_rate=16000,
        callback=None,
    )
    result = recognition.call(file=audio_path)

    if result.status_code == 200:
        sentences = result.output.get("sentence", [])
        text = "".join(s.get("text", "") for s in sentences)
        return text
    else:
        return f"[ERROR: {result.status_code} - {result.message}]"

# ============================================================
# 对比分析
# ============================================================
def clean_text(text):
    """去掉标点、空格、说话人标记，只保留汉字"""
    # 去掉 男：女：男:女: 等标记
    text = re.sub(r"[男女][：:]", "", text)
    return re.sub(r"[^一-鿿]", "", text)

def compare(ground_truth, transcription):
    """对比原文和转录"""
    gt = clean_text(ground_truth)
    tr = clean_text(transcription)

    correct = sum(1 for a, b in zip(gt, tr) if a == b)
    max_len = max(len(gt), len(tr))
    accuracy = round(correct / max_len * 100, 1) if max_len > 0 else 0

    errors = []
    for i, (a, b) in enumerate(zip(gt, tr)):
        if a != b:
            errors.append(f"[{i}]{a}>{b}")
    if len(gt) > len(tr):
        errors.append(f"缺失:{gt[len(tr):]}")
    elif len(tr) > len(gt):
        errors.append(f"多出:{tr[len(gt):]}")

    return {
        "accuracy": accuracy,
        "error_count": len(errors),
        "error_details": "  ".join(errors[:20]),
    }

# ============================================================
# 主流程
# ============================================================
def main():
    # Python 3.6/3.7 兼容：设置输出编码
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    audio_dir = os.path.join(base_dir, "audio_samples")
    output_dir = os.path.join(base_dir, "output")
    os.makedirs(output_dir, exist_ok=True)

    if DASHSCOPE_API_KEY == "sk-your-api-key-here":
        print("❌ 请先在 asr_compare.py 中填入 API Key！")
        return

    # Step 1: Convert audio
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        print("❌ 未找到 ffmpeg。请先: pip install imageio-ffmpeg")
        return
    print(f"🔧 ffmpeg: {ffmpeg}")
    print("🎵 转换立体声 → 单声道 WAV...")
    mono_files = convert_to_mono_wav(ffmpeg, audio_dir)
    print(f"   已转换 {len(mono_files)} 个文件\n")

    # Step 2: Transcribe
    results = []
    print("=" * 65)
    print("  中文对话 ASR 对比分析")
    print("=" * 65)

    for prefix, config in SAMPLES.items():
        label = config["label"]
        desc = config["desc"]
        truth = config["truth"]

        mono_path = mono_files.get(prefix)
        if mono_path is None:
            print(f"\n⚠️  跳过 {label}：未找到音频 ({prefix})")
            results.append({
                "样本": label, "描述": desc,
                "原文字数": len(clean_text(truth)),
                "转录结果": "(缺失)", "识别字数": 0,
                "准确率(%)": "-", "错误数": "-", "主要差异": "-",
            })
            continue

        print(f"\n{'─'*60}")
        print(f"  {label}：{desc}")
        gt_chars = clean_text(truth)
        print(f"  原文({len(gt_chars)}字): {truth.replace(chr(10), ' ')[:80]}...")

        transcription = transcribe(DASHSCOPE_API_KEY, mono_path)
        comp = compare(truth, transcription)

        print(f"  转录({len(clean_text(transcription))}字): {transcription[:80]}...")
        print(f"  准确率: {comp['accuracy']}%  |  错误: {comp['error_count']} 处")
        if comp["error_details"]:
            print(f"  差异: {comp['error_details'][:200]}")

        results.append({
            "样本": label,
            "描述": desc,
            "原文字数": len(gt_chars),
            "转录结果": transcription,
            "识别字数": len(clean_text(transcription)),
            "准确率(%)": comp["accuracy"],
            "错误数": comp["error_count"],
            "主要差异": comp["error_details"],
        })

        time.sleep(0.5)

    # Step 3: Save CSV
    csv_path = os.path.join(output_dir, "results.csv")
    fields = ["样本", "描述", "原文字数", "转录结果", "识别字数", "准确率(%)", "错误数", "主要差异"]
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    # Summary table
    print(f"\n{'='*65}")
    print(f"  结果已保存: {csv_path}")
    print(f"{'='*65}")
    print(f"\n{'样本':<18} {'描述':<16} {'准确率':>6}  {'错误':>4}")
    print(f"{'─'*48}")
    for r in results:
        acc = f"{r['准确率(%)']}%" if isinstance(r["准确率(%)"], (int, float)) else "-"
        err = str(r["错误数"]) if isinstance(r["错误数"], int) else "-"
        print(f"  {r['样本']:<16}  {r['描述']:<14}  {acc:>6}  {err:>4}")


if __name__ == "__main__":
    main()
