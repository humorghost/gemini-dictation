from google import genai
from google.genai import types
import streamlit as st
import os
import re
import io
import tempfile
import time
import json
import hashlib
from pathlib import Path
from pydub import AudioSegment
from opencc_purepy import OpenCC
try:
    import jieba
except ImportError:
    jieba = None

# 嘗試自動從環境變數讀取 API Key
default_key = os.environ.get("GEMINI_API_KEY", "")

st.set_page_config(page_title="Gemini 聽打小幫手", page_icon="🎙️", layout="wide")

st.markdown(
    """
    <style>
    html, body, [class*="css"] { font-size: 16px; }
    .stTextArea textarea { font-size: 16px !important; }
    .stTextInput input { font-size: 16px !important; }
    .stRadio label, .stCheckbox label, .stMarkdown p { font-size: 16px !important; }
    .stHeader a, h1 a, h2 a, h3 a { display: none !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🎙️ Gemini 聽打小幫手")
st.markdown(
    "支援錄音與音訊上傳，提供多種 AI 處理模式、排版風格與基本文字編輯功能。"
)
st.markdown("---")

# 側邊欄：系統設定與各項功能開關
with st.sidebar:
    st.header("⚙️ 系統設定")
    api_key = st.text_input(
        "Gemini API Key",
        value=default_key,
        type="password",
        placeholder="請輸入你的 API Key"
    )

    st.markdown("---")
    st.header("🧠 處理模式")
    task_mode = st.selectbox(
        "選擇任務類型：",
        [
            "逐字稿",
            "會議記錄與摘要",
            "重點行動清單",
        ],
    )

    # 動態聯動：根據不同的處理模式，提供對應的排版風格選項
    st.markdown("---")
    st.header("📐 排版風格")

    srt_start_offset = 0.0
    srt_end_offset = 0.2
    srt_gap_threshold = 0.5
    subtitle_main_language = "🇹🇼 中文"
    auto_split_enabled = False
    auto_split_trigger_chars = 18
    auto_split_min_chars = 6

    if task_mode == "逐字稿":
        output_mode = st.radio(
            "選擇排版方式：",
            [
                "文章段落",
                "對話分行",
                "影視字幕",
            ],
        )

        # 🎬 如果選到影視字幕，保留時間微調與自動斷句設定
        if output_mode == "影視字幕":
            st.markdown("🎬 **影視字幕設定**")

            subtitle_main_language = st.selectbox(
                "影片主要語言",
                ["🇹🇼 中文", "🇺🇸 英文", "🇯🇵 日文", "🇰🇷 韓文", "🌐 自動判斷"],
                index=0,
                help="依影片主要語言套用對應的字幕標點與斷句規則。",
            )

            srt_start_offset = st.slider(
                "起始點提早 (秒)",
                min_value=0.0,
                max_value=0.5,
                value=0.1,
                step=0.1,
                help="將每句字幕的開始時間向前延伸，0代表不提早。",
            )
            srt_end_offset = st.slider(
                "結束點延長 (秒)",
                min_value=0.0,
                max_value=0.5,
                value=0.1,
                step=0.1,
                help="將每句字幕的結束時間向後延伸，0代表不延長。",
            )
            srt_gap_threshold = st.slider(
                "自動黏貼間隔 (秒)",
                min_value=0.0,
                max_value=1.0,
                value=0.2,
                step=0.1,
                help="若前後兩句間隔小於此秒數，將自動延長前句以無縫接軌，解決畫面閃爍。",
            )

            auto_split_enabled = st.checkbox(
                "自動斷句",
                value=True,
                help="當單句字幕過長時，自動在較自然的位置斷句。",
            )
            auto_split_trigger_chars = st.slider(
                "長句自動斷句門檻 (字數)",
                min_value=12,
                max_value=30,
                value=18,
                step=1,
                disabled=not auto_split_enabled,
                help="句子超過這個字數時，才會嘗試自動斷句。",
            )
            auto_split_min_chars = st.slider(
                "斷句後每段最少字數",
                min_value=1,
                max_value=10,
                value=6,
                step=1,
                disabled=not auto_split_enabled,
                help="斷句後每一段至少保留這個字數，避免出現過短的字幕。",
            )

    elif task_mode == "會議記錄與摘要":
        output_mode = st.radio(
            "選擇排版方式：",
            [
                "文章段落",
                "結構化大綱",
            ],
        )
    else:  # 行動清單
        output_mode = st.radio(
            "選擇排版方式：",
            [
                "項目符號 (Bullet points)",
                "數字序號 (1, 2, 3...)",
                "步驟流程圖 (Step-by-step)",
            ],
        )

    st.markdown("---")
    st.header("✍️ 智慧校稿")
    proofreading_level = st.selectbox(
        "校稿程度",
        options=["基本", "通順", "正式"],
        index=0,
    )

    st.markdown("---")
    st.header("😀 表情符號")
    use_emoji = st.checkbox("自動加入 Emoji", value=False)
    emoji_level = "中等"
    if use_emoji:
        emoji_level = st.select_slider(
            "使用頻率", options=["少量", "中等", "大量"], value="中等"
        )


# -----------------------------
# 音訊 / Gemini / SRT 輔助函式
# -----------------------------
FLASH_LITE_MODEL = "gemini-3.5-flash-lite"
TRANSCRIBE_MODEL = "gemini-3.5-transcribe"
CHUNK_MS = 10 * 60 * 1000       # 15 分鐘一段；word-level timestamps 官方上限為 30 分鐘
CHUNK_OVERLAP_MS = 1000         # 前後重疊 1 秒，降低切在字中間的風險

# OpenCC：將 Transcribe 的簡體中文轉成臺灣常用繁體，且不碰時間戳
try:
    _opencc_tw = OpenCC("s2twp")
except Exception:
    _opencc_tw = None

try:
    _opencc_t2s = OpenCC("t2s")
except Exception:
    _opencc_t2s = None

_JIEBA_TW_EXTRA_WORDS = (
    "螢幕", "電腦", "筆電", "軟體", "硬體", "滑鼠", "鍵盤", "顯卡", "顯示卡",
    "記憶體", "硬碟", "處理器", "主機板", "手機", "耳機", "麥克風", "攝影機",
    "解析度", "更新率", "對比度", "續航力", "充電器", "網路", "無線", "藍牙",
    "檔案", "資料夾", "系統", "介面", "按鈕", "設定", "功能", "體驗", "表現",
    "設計", "質感", "價格", "預算", "性價比", "台灣", "臺灣", "台北", "新北",
    "桃園", "台中", "台南", "高雄", "捷運", "的話", "的時候", "這樣子", "怎麼樣",
    "其實", "基本上", "老實說", "簡單來說", "換句話說", "也就是說", "比方說",
    "特別是", "尤其是", "不得不", "看起來", "聽起來", "用起來", "說真的",
    "開箱", "實測", "評測", "推薦", "比較", "非常", "完全", "一樣", "不同",
    "問題", "地方", "東西", "時間", "時候", "應該", "已經", "一直", "覺得",
    "知道", "看到", "發現", "使用", "開始", "進行", "需要", "希望",
)


@st.cache_resource
def _init_jieba_tokenizer():
    """快取初始化 jieba 分詞器並補充台灣常用詞，避免每次重跑重複載入。"""
    if jieba is None:
        return None
    for word in _JIEBA_TW_EXTRA_WORDS:
        jieba.add_word(word, freq=50000)
    jieba.initialize()
    return jieba


def guess_mime_and_format(uploaded_name: str, is_live: bool = False):
    """回傳 (mime_type, pydub_format)。現場錄音固定為 WAV。"""
    if is_live:
        return "audio/wav", "wav"
    ext = Path(uploaded_name or "").suffix.lower().lstrip(".")
    mapping = {
        "mp3": ("audio/mp3", "mp3"),
        "wav": ("audio/wav", "wav"),
        "m4a": ("audio/m4a", "m4a"),
        "aac": ("audio/aac", "aac"),
        "ogg": ("audio/ogg", "ogg"),
        "flac": ("audio/flac", "flac"),
        "aiff": ("audio/aiff", "aiff"),
        "opus": ("audio/opus", "opus"),
        "webm": ("audio/webm", "webm"),
    }
    return mapping.get(ext, ("application/octet-stream", ext or "wav"))


def split_audio_bytes(audio_bytes: bytes, source_format: str):
    """將音訊轉為 16kHz 單聲道並依 CHUNK_MS 切片為 WAV，回傳 [(bytes, offset_sec), ...]。"""
    audio = AudioSegment.from_file(io.BytesIO(audio_bytes), format=source_format)
    audio = audio.set_channels(1).set_frame_rate(16000)
    total_ms = len(audio)
    if total_ms <= CHUNK_MS:
        buf = io.BytesIO()
        audio.export(buf, format="wav")
        return [(buf.getvalue(), 0.0)]

    chunks = []
    start = 0
    while start < total_ms:
        end = min(start + CHUNK_MS, total_ms)
        # 除最後一段外，讓下一段向前重疊 1 秒。
        chunk_start = max(0, start - (CHUNK_OVERLAP_MS if start > 0 else 0))
        chunk = audio[chunk_start:end]
        buf = io.BytesIO()
        chunk.export(buf, format="wav")
        chunks.append((buf.getvalue(), chunk_start / 1000.0))
        start = end
    return chunks


def parse_offset_seconds(value):
    """Google annotation 的 offset 通常是 '0.100s'，也兼容 timedelta。"""
    if value is None:
        return None
    if hasattr(value, "total_seconds"):
        return float(value.total_seconds())
    s = str(value).strip()
    if s.endswith("s"):
        s = s[:-1]
    try:
        return float(s)
    except ValueError:
        m = re.search(r"([0-9]+(?:\.[0-9]+)?)", s)
        return float(m.group(1)) if m else None


def extract_word_annotations(interaction):
    """依照 Google 官方文件，從 interaction.steps/content/annotations 擷取 word_info。"""
    words = []
    for step in getattr(interaction, "steps", []) or []:
        for content in getattr(step, "content", []) or []:
            for annotation in getattr(content, "annotations", []) or []:
                if getattr(annotation, "type", None) == "word_info":
                    text = getattr(annotation, "text", None)
                    start = parse_offset_seconds(getattr(annotation, "start_offset", None))
                    end = parse_offset_seconds(getattr(annotation, "end_offset", None))
                    if text and start is not None and end is not None:
                        words.append({
                            "text": str(text),
                            "start_sec": start,
                            "end_sec": end,
                            "speaker": getattr(annotation, "speaker", None),
                        })
    return words


def serialize_transcribe_interaction(interaction):
    """將 Gemini Interactions API 回應轉成可下載的 JSON 資料。"""
    if isinstance(interaction, dict):
        return interaction

    # google-genai SDK 的模型物件通常支援 Pydantic model_dump。
    if hasattr(interaction, "model_dump"):
        try:
            return interaction.model_dump(mode="json", exclude_none=True)
        except TypeError:
            return interaction.model_dump()

    if hasattr(interaction, "model_dump_json"):
        return json.loads(interaction.model_dump_json(exclude_none=True))

    if hasattr(interaction, "to_json_dict"):
        return interaction.to_json_dict()

    raise TypeError("目前的 Google GenAI SDK 回應物件不支援已知的 JSON 序列化方式。")


def normalize_word_for_dedupe(text):
    return re.sub(r"\s+", "", str(text)).strip().lower()


def transcribe_one_chunk(
    client, chunk_bytes, offset_sec, progress_text=None,
    raw_transcribe_chunks=None, chunk_index=None,
):
    """使用 Gemini 3.5 Transcribe + word-level timestamps。"""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        f.write(chunk_bytes)
        temp_path = f.name
    audio_file = None
    try:
        # 明確指定上傳檔的 MIME type，避免 macOS / Python mimetypes
        # 把 .wav 判成 audio/x-wav，進而與 Interactions API 的 audio/wav 不一致。
        audio_file = client.files.upload(
            file=temp_path,
            config=types.UploadFileConfig(mime_type="audio/wav"),
        )
        uploaded_mime = getattr(audio_file, "mime_type", None) or "audio/wav"
        # Gemini 3.5 Transcribe 官方支援的 WAV MIME 是 audio/wav。
        # 若 SDK/環境仍回報 audio/x-wav，統一成 API 要求的 audio/wav。
        if uploaded_mime == "audio/x-wav":
            uploaded_mime = "audio/wav"

        interaction = client.interactions.create(
            model=TRANSCRIBE_MODEL,
            input=[
                {
                    "type": "audio",
                    "uri": audio_file.uri,
                    "mime_type": uploaded_mime,
                }
            ],
            generation_config={
                "transcription_config": {
                    "mode": {
                        "type": "verbatim",
                        "timestamp_granularities": ["word"],
                    },
                    # 不鎖死語言，讓模型自動偵測並處理中英日韓夾雜。
                    "language_codes": [],
                }
            },
        )

        # 可選擇保留每個 chunk 的完整 API 回應；序列化失敗不影響字幕生成。
        if raw_transcribe_chunks is not None:
            try:
                raw_payload = serialize_transcribe_interaction(interaction)
                raw_transcribe_chunks.append({
                    "chunk_index": chunk_index,
                    "chunk_offset_sec": float(offset_sec),
                    "interaction": raw_payload,
                })
            except Exception as serialize_error:
                raw_transcribe_chunks.append({
                    "chunk_index": chunk_index,
                    "chunk_offset_sec": float(offset_sec),
                    "serialization_error": str(serialize_error),
                })

        words = extract_word_annotations(interaction)
        if not words:
            # API/SDK 變動時，至少保留完整 transcript，避免整段資料遺失。
            fallback = getattr(interaction, "output_text", "") or ""
            if fallback.strip():
                return [{
                    "text": fallback.strip(),
                    "start_sec": offset_sec,
                    "end_sec": offset_sec + 2.0,
                    "speaker": None,
                }], True
            return [], False

        for w in words:
            w["start_sec"] += offset_sec
            w["end_sec"] += offset_sec
        return words, False
    finally:
        if audio_file is not None:
            try:
                client.files.delete(name=audio_file.name)
            except Exception:
                pass
        try:
            os.unlink(temp_path)
        except OSError:
            pass


def transcribe_with_timestamps(
    client, audio_bytes, source_format, progress_bar=None, status_box=None,
    raw_transcribe_chunks=None,
):
    """自動切片；依 CHUNK_MS 分段辨識並去除重疊詞彙。"""
    chunks = split_audio_bytes(audio_bytes, source_format)
    all_words = []
    fallback_used = False

    for i, (chunk_bytes, offset_sec) in enumerate(chunks, 1):
        if status_box:
            status_box.info(f"🎙️ 正在辨識第 {i}/{len(chunks)} 段")
        # API 偶發 429/5xx 時做少量退避重試，不無限重試。
        last_error = None
        for attempt in range(3):
            try:
                words, used_fallback = transcribe_one_chunk(
                    client,
                    chunk_bytes,
                    offset_sec,
                    raw_transcribe_chunks=raw_transcribe_chunks,
                    chunk_index=i,
                )
                fallback_used = fallback_used or used_fallback
                all_words.extend(words)
                last_error = None
                break
            except Exception as e:
                last_error = e
                if attempt < 2:
                    time.sleep(2 ** attempt)
        if last_error is not None:
            raise last_error
        if progress_bar:
            progress_bar.progress(i / len(chunks))

    # 依時間排序，並去除切片重疊造成的重複詞。
    all_words.sort(key=lambda x: (x["start_sec"], x["end_sec"]))
    deduped = []
    for word in all_words:
        if deduped:
            prev = deduped[-1]
            overlap = word["start_sec"] < prev["end_sec"] + 0.15
            same = normalize_word_for_dedupe(word["text"]) == normalize_word_for_dedupe(prev["text"])
            if overlap and same:
                # 保留較早、較完整的時間範圍。
                prev["end_sec"] = max(prev["end_sec"], word["end_sec"])
                continue
        deduped.append(word)
    return deduped, len(chunks), fallback_used


def _subtitle_language_for_token(main_language, text):
    """自動判斷模式下，依目前 token 的文字特徵選擇標點規則。"""
    language = str(main_language or "")
    if "中文" in language:
        return "zh"
    if "日文" in language:
        return "ja"
    if "英文" in language:
        return "en"
    if "韓文" in language:
        return "ko"

    sample = str(text or "")
    if _has_japanese_kana(sample):
        return "ja"
    if _has_korean(sample):
        return "ko"
    if _has_cjk_han(sample):
        return "zh"
    if _has_latin(sample):
        return "en"
    return "zh"


def _subtitle_boundary_marks(main_language, text):
    """回傳該語言用來切分字幕的標點；中文刻意不把頓號「、」當斷點。"""
    language = _subtitle_language_for_token(main_language, text)
    if language == "zh":
        return "，。？?"
    if language == "ja":
        return "、。，？?"
    if language == "en":
        return ",.?"
    if language == "ko":
        return ",.，。？?"
    return "，。？?"


def normalize_subtitle_punctuation(text, main_language="🇹🇼 中文"):
    """移除字幕斷句使用的標點；不改動其他文字與時間。"""
    result = str(text or "")
    language = _subtitle_language_for_token(main_language, result)

    if language == "zh":
        # 中文頓號不直接刪除，改以單一半形空格保留詞組分隔。
        result = result.replace("、", " ")
        marks = "，。？?"
    elif language == "ja":
        marks = "、。，？?"
    elif language == "en":
        marks = ",.?"
    elif language == "ko":
        marks = ",.，。？?"
    else:
        marks = ""

    return re.sub(r" +", " ", result.translate(str.maketrans("", "", marks))).strip()


def clean_subtitle_token(text):
    """清理 token 空白，不在此處進行斷句或文字改寫。"""
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _has_cjk_han(text):
    return bool(re.search(r"[\u3400-\u4dbf\u4e00-\u9fff]", text))


def _has_korean(text):
    return bool(re.search(r"[\uac00-\ud7af]", text))


def _has_latin(text):
    return bool(re.search(r"[A-Za-z]", text))


def _has_japanese_kana(text):
    return bool(re.search(r"[\u3040-\u30ff]", text))


def join_subtitle_tokens(tokens):
    """以語言特性組合 token：中文／日文不強插空格，英文／韓文保留自然詞間空格。"""
    out = ""
    for token in tokens:
        t = clean_subtitle_token(token)
        if not t:
            continue
        if not out:
            out = t
            continue

        if re.search(r"[A-Za-z0-9]$", out) and re.match(r"^[A-Za-z0-9]", t):
            out += " " + t
        elif _has_korean(out) and _has_korean(t) and not out.endswith(" "):
            out += " " + t
        else:
            out += t
    return out


def traditionalize_text(text):
    """轉成臺灣正體／常用詞；失敗時保留原文。"""
    if not text:
        return text
    if _opencc_tw is None:
        return text
    try:
        return _opencc_tw.convert(text)
    except Exception:
        return text


def _apply_subtitle_time_adjustments(
    segments, start_offset=0.0, end_offset=0.2, gap_threshold=0.5
):
    """依序套用：起始點提早與前句避重疊 → 結束點延長 → 自動黏貼。"""
    if not segments:
        return []

    processed = []
    for seg in segments:
        start = max(0.0, float(seg["start_sec"]) - float(start_offset))
        end = float(seg["end_sec"])
        if end < start:
            end = start
        processed.append({
            "start_sec": start,
            "end_sec": end,
            "text": seg["text"],
        })

    # 第一步：起始點提早後，若新句與前句重疊，縮短前句結束點。
    for i in range(1, len(processed)):
        previous = processed[i - 1]
        current = processed[i]
        if previous["end_sec"] > current["start_sec"]:
            previous["end_sec"] = current["start_sec"]

    # 第二步：只有尚未接觸下一句的字幕才延長；絕不延伸進下一句。
    for i, seg in enumerate(processed):
        if i == len(processed) - 1:
            seg["end_sec"] += float(end_offset)
            continue

        next_start = processed[i + 1]["start_sec"]
        if seg["end_sec"] < next_start:
            seg["end_sec"] = min(seg["end_sec"] + float(end_offset), next_start)

    # 第三步：只把低於門檻的剩餘間隔黏起來。
    for i in range(len(processed) - 1):
        gap = processed[i + 1]["start_sec"] - processed[i]["end_sec"]
        if 0 <= gap < float(gap_threshold):
            processed[i]["end_sec"] = processed[i + 1]["start_sec"]

    return processed


def _long_sentence_language(main_language, text):
    """只允許中、日、韓文進入長句批次斷句。"""
    language = _subtitle_language_for_token(main_language, text)
    return language if language in ("zh", "ja", "ko") else None


def _non_space_char_count(text):
    return len(re.sub(r"\s+", "", str(text or "")))


def _clear_batch_split_state():
    st.session_state["batch_split_started"] = False
    st.session_state["batch_split_working_lines"] = []
    st.session_state["batch_split_targets"] = []
    st.session_state["batch_split_position"] = 0
    for key in list(st.session_state.keys()):
        if key.startswith("batch_split_editor_"):
            st.session_state.pop(key, None)


@st.dialog("📝 長句批次斷句", width="large")
def _render_batch_split_dialog(main_language):
    """以人工插入換行處理長字幕；只允許換行，不能更改原始字串。"""
    if not st.session_state.get("batch_split_started", False):

        threshold = st.slider("長句門檻（不含空白字元）", 5, 35, 20, 1, key="batch_split_threshold")

        if st.button("開始批次斷句", type="primary", use_container_width=True):
            _clear_batch_split_state()
            source_text = st.session_state.get("editable_text", "")
            lines = source_text.splitlines()
            target_indices = [
                i for i, line in enumerate(lines)
                if _long_sentence_language(main_language, line)
                and _non_space_char_count(line) >= threshold
            ]
            st.session_state["batch_split_run_id"] = st.session_state.get("batch_split_run_id", 0) + 1
            st.session_state["batch_split_working_lines"] = lines
            st.session_state["batch_split_targets"] = target_indices
            st.session_state["batch_split_position"] = 0
            st.session_state["batch_split_started"] = True
            st.session_state["batch_split_threshold_used"] = threshold
            st.rerun()
        if st.button("取消", use_container_width=True):
            _clear_batch_split_state()
            st.rerun()
        return

    lines = st.session_state.get("batch_split_working_lines", [])
    targets = st.session_state.get("batch_split_targets", [])
    position = st.session_state.get("batch_split_position", 0)
    run_id = st.session_state.get("batch_split_run_id", 0)

    if position >= len(targets):
        st.success(f"所有符合條件的長句已處理完成（共 {len(targets)} 句）。")
        st.caption("按完成後才會將斷句結果套用到原本的處理結果；取消則不會改動原文。")
        col_finish, col_cancel = st.columns(2)
        with col_finish:
            if st.button("完成並套用", type="primary", use_container_width=True):
                final_text = "\n".join(lines)
                st.session_state["editable_text"] = final_text
                st.session_state["editable_text_widget"] = final_text
                _clear_batch_split_state()
                st.rerun()
        with col_cancel:
            if st.button("取消並放棄", use_container_width=True):
                _clear_batch_split_state()
                st.rerun()
        return

    line_index = targets[position]
    original_line = lines[line_index]
    editor_key = f"batch_split_editor_{run_id}_{position}"
    st.progress((position + 1) / max(len(targets), 1))
    st.markdown(f"**第 {position + 1} / {len(targets)} 句**　｜　門檻：{st.session_state.get('batch_split_threshold_used', 20)} 字")
    st.warning("本功能僅供斷句使用，請勿刪除、修改或新增文字。")
    st.text_area("在想斷句的地方按 Enter 換行", value=original_line, key=editor_key, height=160)

    edited = st.session_state.get(editor_key, original_line)
    parts = [part for part in edited.replace("\r", "").split("\n")]
    normalized = edited.replace("\r", "").replace("\n", "")
    original_normalized = original_line.replace("\r", "").replace("\n", "")
    valid = normalized == original_normalized and all(part.strip() != "" for part in parts)
    if not valid:
        st.error("內容與原句不同或包含空白段落。請只插入換行，並完整保留所有原文字。")
    elif len(parts) > 1:
        st.caption(f"目前預計將此句拆成 {len(parts)} 行。")

    def move_to(next_position):
        st.session_state["batch_split_position"] = max(0, min(next_position, len(targets)))

    c_prev, c_apply, c_skip, c_cancel = st.columns(4)
    with c_prev:
        if st.button("上一句", disabled=position == 0, use_container_width=True):
            move_to(position - 1)
            st.rerun()
    with c_apply:
        if st.button("套用並跳至下一句", disabled=not valid, type="primary", use_container_width=True):
            lines[line_index] = edited
            st.session_state["batch_split_working_lines"] = lines
            move_to(position + 1)
            st.rerun()
    with c_skip:
        if st.button("跳過（不斷句）", use_container_width=True):
            move_to(position + 1)
            st.rerun()
    with c_cancel:
        if st.button("取消並退出", use_container_width=True):
            _clear_batch_split_state()
            st.rerun()


_ZH_BREAK_BEFORE_STRONG = (
    "但是", "可是", "不過", "然而", "所以", "因此", "而且", "並且",
    "然後", "接著", "另外", "同時", "否則", "不然", "除非", "只要",
    "如果", "假如", "雖然", "儘管", "因為", "由於", "或者是", "還是說",
)
_ZH_BREAK_BEFORE_MEDIUM = (
    "其實", "基本上", "老實說", "簡單來說", "換句話說", "也就是說",
    "比方說", "例如", "像是", "特別是", "尤其是", "甚至", "反而",
    "結果", "最後", "首先", "再來", "總之", "就是", "代表", "意思是",
)
_ZH_BREAK_BEFORE_WEAK = (
    "我們", "大家", "你們", "他們", "它們", "這個", "那個",
    "這裡", "那裡", "現在", "目前", "今天", "這時候", "接下來",
)
_ZH_BREAK_AFTER_STRONG = (
    "的話", "的時候", "之後", "之前", "以後", "以前", "以來",
    "來說", "而言", "方面", "為止", "起見", "為例",
)
_ZH_NO_BREAK_BEFORE = (
    "的話", "的時候", "之後", "之前", "以後", "以前", "以來", "來說", "而言",
    "的", "得", "地", "了", "著", "過", "嗎", "呢", "吧", "啊", "嘛",
    "喔", "哦", "們", "個", "種", "次", "年", "月", "日", "元", "塊",
    "秒", "分", "點", "倍", "成",
)
_ZH_NO_BREAK_AFTER = (
    "的", "得", "地", "在", "把", "被", "將", "給", "跟", "和", "與",
    "或", "及", "對", "於", "從", "向", "往", "為", "以", "由", "讓",
    "使", "叫", "請", "最", "很", "超", "太", "更", "非常", "特別",
    "比較", "這", "那", "每", "各", "某", "第", "帶", "幫", "教", "陪",
)
_ZH_NO_BREAK_AFTER_WEAK = (
    "了", "著", "過", "是", "有", "會", "能", "要", "想", "去", "來",
)
# 若 Transcribe 回傳為逐字 token（非詞組）且未安裝 jieba，避免將常見雙字詞硬生生拆開。
_ZH_COMMON_COMPOUND_PAIRS = {
    "覺得", "因為", "所以", "可以", "沒有", "什麼", "時候", "如果", "雖然",
    "但是", "可是", "不過", "自己", "問題", "地方", "東西", "開始", "使用",
    "畫面", "聲音", "螢幕", "產品", "功能", "設計", "價格", "其實", "非常",
    "應該", "已經", "一直", "完全", "一樣", "不同", "出來", "起來", "下去",
    "進來", "我們", "你們", "他們", "大家", "這個", "那個", "這樣", "那樣",
    "怎麼", "一定", "進行", "需要", "希望", "知道", "看到", "發現", "系統",
    "軟體", "硬體", "手機", "電腦", "時間", "方式", "部分", "情況", "結果",
    "機會", "經驗", "內容", "工作", "生活", "世界", "台灣", "臺灣", "基本",
    "比較", "特別", "簡單", "容易", "清楚", "主要", "重要", "方便", "表現",
}
_EN_BREAK_BEFORE = (
    "but ", "and ", "so ", "because ", "however ", "although ", "though ",
    "while ", "since ", "unless ", "until ", "when ", "where ", "which ",
    "who ", "that ", "then ", "if ",
)
_EN_NO_BREAK_AFTER = (
    "a", "an", "the", "to", "of", "in", "on", "at", "for", "with", "from",
    "by", "is", "are", "was", "were", "be", "my", "your", "his", "her",
    "their", "our", "this", "that",
)
_JA_BREAK_AFTER = (
    "が", "けど", "けれど", "けれども", "ので", "から", "たら",
    "なら", "ても", "でも", "のに", "て", "で", "し", "は", "も",
)
_JA_NO_BREAK_BEFORE = (
    "は", "が", "を", "に", "で", "へ", "と", "も", "の", "から",
    "まで", "より", "って", "だ", "です", "ます", "た", "て", "ない",
)
_JA_NO_BREAK_AFTER = ("の", "この", "その", "あの", "どの")
_KO_BREAK_BEFORE = ("그런데", "하지만", "그리고", "그래서", "그러면", "왜냐하면")
_KO_NO_BREAK_AFTER = ("이", "그", "저", "새", "한", "두", "세", "네")


def _get_jieba_internal_positions(token_texts):
    """使用 jieba 取得不可拆分的詞內部字元位置，並對位回 token 切分點。"""
    jb = _init_jieba_tokenizer()
    if jb is None or not token_texts:
        return None, {}

    joined = ""
    boundary_char_pos = {}
    for idx, raw_text in enumerate(token_texts):
        t = clean_subtitle_token(raw_text)
        if not t:
            if idx > 0:
                boundary_char_pos[idx] = len(joined)
            continue
        if idx > 0:
            boundary_char_pos[idx] = len(joined)
        if not joined:
            joined = t
        elif re.search(r"[A-Za-z0-9]$", joined) and re.match(r"^[A-Za-z0-9]", t):
            joined += " " + t
        elif _has_korean(joined) and _has_korean(t) and not joined.endswith(" "):
            joined += " " + t
        else:
            joined += t

    internal_positions = set()

    def collect_spans(text_sample):
        for word, start, end in jb.tokenize(text_sample, mode="default"):
            span_len = end - start
            if 2 <= span_len <= 4 and _has_cjk_han(word):
                for pos in range(start + 1, end):
                    internal_positions.add(pos)

    collect_spans(joined)

    # 搭配 t2s（一對一字元繁轉簡）捕捉 jieba 預設詞庫中的更多詞彙
    if _opencc_t2s is not None:
        try:
            simplified = _opencc_t2s.convert(joined)
            if len(simplified) == len(joined):
                collect_spans(simplified)
        except Exception:
            pass

    return internal_positions, boundary_char_pos


def _find_best_rule_split_index(word_items, main_language="🇹🇼 中文", min_part_chars=6):
    """依語法詞界、jieba 分詞保護、長度平衡與微停頓評分，找出最適合切分的 word_items 索引。"""
    n = len(word_items)
    if n < 2:
        return None

    token_texts = [traditionalize_text(str(item.get("text", "") or "")) for item in word_items]
    full_text = join_subtitle_tokens(token_texts)
    lang = _subtitle_language_for_token(main_language, full_text)

    eff_min_chars = max(min_part_chars * 2, 12) if lang == "en" else min_part_chars
    token_char_lens = [_non_space_char_count(t) for t in token_texts]
    non_empty_lens = [c for c in token_char_lens if c > 0]
    avg_token_len = sum(non_empty_lens) / max(1, len(non_empty_lens))

    internal_positions = None
    boundary_char_pos = {}
    if lang == "zh":
        internal_positions, boundary_char_pos = _get_jieba_internal_positions(token_texts)

    prefix_chars = [0]
    for c in token_char_lens:
        prefix_chars.append(prefix_chars[-1] + c)
    total_chars = prefix_chars[-1]

    if total_chars < eff_min_chars * 2:
        return None

    best_idx = None
    best_score = -1e9
    min_accept_score = 30.0

    for idx in range(1, n):
        left_chars = prefix_chars[idx]
        right_chars = total_chars - left_chars
        if left_chars < eff_min_chars or right_chars < eff_min_chars:
            continue

        left_raw = token_texts[idx - 1].strip()
        right_raw = token_texts[idx].strip()
        if not left_raw or not right_raw:
            continue

        # 避免切在成對引號、括號、英文縮寫撇號或單位符號中間
        if right_raw.startswith(("'", "’", "-", "」", "』", "）", ")", "”", "%", "％")):
            continue
        if left_raw.endswith(("「", "『", "（", "(", "“", "-", "$", "NT$")):
            continue

        ends_with_dunhao = left_raw.endswith("、")
        left_joined = normalize_subtitle_punctuation(
            join_subtitle_tokens(token_texts[:idx]), main_language
        ).strip()
        right_joined = normalize_subtitle_punctuation(
            join_subtitle_tokens(token_texts[idx:]), main_language
        ).strip()
        if not left_joined or not right_joined:
            continue

        score = 0.0

        # 1. 長度平衡分（越接近對半切，分數越高）
        ratio = min(left_chars, right_chars) / max(left_chars, right_chars)
        score += 25.0 * ratio

        # 2. 微停頓與隱性拉長詞加分（即使不到 0.3 秒也納入輔助）
        try:
            gap = max(
                0.0,
                float(word_items[idx].get("start_sec", 0.0))
                - float(word_items[idx - 1].get("end_sec", 0.0)),
            )
            score += min(20.0, gap * 50.0)
        except (TypeError, ValueError):
            pass

        try:
            prev_dur = max(
                0.0,
                float(word_items[idx - 1].get("end_sec", 0.0))
                - float(word_items[idx - 1].get("start_sec", 0.0)),
            )
            prev_chars = max(1, _non_space_char_count(left_raw))
            if prev_dur / prev_chars >= 0.45:
                score += 6.0
        except (TypeError, ValueError):
            pass

        # 3. 語言別語法線索與詞界評分
        if lang == "zh":
            char_pos = boundary_char_pos.get(idx)
            if internal_positions is not None and char_pos is not None:
                if char_pos in internal_positions:
                    # 切在 jieba 認定的詞語內部 → 重扣分，避免拆散詞彙
                    score -= 65.0
                else:
                    # 落在乾淨的詞邊界上 → 適度加分，配合平衡分讓接近中點的長句也能安全切分
                    score += 8.0
            elif avg_token_len <= 1.3 and left_joined[-1] + right_joined[0] in _ZH_COMMON_COMPOUND_PAIRS:
                score -= 50.0

            if ends_with_dunhao:
                score += 35.0
            if right_joined.startswith(_ZH_BREAK_BEFORE_STRONG):
                score += 50.0
            elif right_joined.startswith(_ZH_BREAK_BEFORE_MEDIUM):
                score += 30.0
            elif right_joined.startswith(_ZH_BREAK_BEFORE_WEAK):
                score += 12.0

            if left_joined.endswith(_ZH_BREAK_AFTER_STRONG):
                score += 45.0

            if right_joined.startswith(_ZH_NO_BREAK_BEFORE):
                score -= 55.0
            if left_joined.endswith(_ZH_NO_BREAK_AFTER):
                score -= 60.0
            elif left_joined.endswith(_ZH_NO_BREAK_AFTER_WEAK):
                score -= 35.0

            # 避免拆散「數字/指示詞 + 量詞」（例如：一台、這個）
            if (
                re.search(r"[一兩三四五六七八九十幾這那每各某]$", left_joined)
                and right_joined[0] in "個位件台支條張本顆種次天年個月點"
            ):
                score -= 55.0

        elif lang == "en":
            left_lower = left_joined.lower()
            right_lower = right_joined.lower()
            if right_lower.startswith(_EN_BREAK_BEFORE):
                score += 45.0
            last_word = left_lower.split()[-1] if left_lower.split() else ""
            if last_word in _EN_NO_BREAK_AFTER:
                score -= 55.0

        elif lang == "ja":
            if left_joined.endswith(_JA_BREAK_AFTER):
                score += 40.0
            if right_joined.startswith(_JA_NO_BREAK_BEFORE):
                score -= 60.0
            if left_joined.endswith(_JA_NO_BREAK_AFTER):
                score -= 50.0

        elif lang == "ko":
            if right_joined.startswith(_KO_BREAK_BEFORE):
                score += 45.0
            last_word = left_joined.split()[-1] if left_joined.split() else ""
            if last_word in _KO_NO_BREAK_AFTER:
                score -= 50.0

        if score > best_score:
            best_score = score
            best_idx = idx

    return best_idx if best_score >= min_accept_score else None


def split_word_items_by_rules(
    word_items, main_language="🇹🇼 中文", trigger_chars=18, min_part_chars=6, _depth=0
):
    """針對長標點區段，遞迴使用 Python 規則評分切分；絕不改動文字或詞級時間。"""
    if not word_items:
        return []

    full_text = join_subtitle_tokens([item.get("text", "") for item in word_items])
    lang = _subtitle_language_for_token(main_language, full_text)
    eff_trigger = max(trigger_chars * 2, 34) if lang == "en" else trigger_chars

    total_chars = sum(_non_space_char_count(item.get("text", "")) for item in word_items)
    if total_chars <= eff_trigger or _depth >= 6:
        return [word_items]

    split_idx = _find_best_rule_split_index(
        word_items, main_language=main_language, min_part_chars=min_part_chars
    )
    if split_idx is None:
        return [word_items]

    left_items = word_items[:split_idx]
    right_items = word_items[split_idx:]
    return (
        split_word_items_by_rules(
            left_items,
            main_language=main_language,
            trigger_chars=trigger_chars,
            min_part_chars=min_part_chars,
            _depth=_depth + 1,
        )
        + split_word_items_by_rules(
            right_items,
            main_language=main_language,
            trigger_chars=trigger_chars,
            min_part_chars=min_part_chars,
            _depth=_depth + 1,
        )
    )


def build_subtitle_segments(
    words, main_language="🇹🇼 中文",
    start_offset=0.0, end_offset=0.2, gap_threshold=0.5, client=None,
    auto_split_enabled=False, auto_split_trigger_chars=18, auto_split_min_chars=6,
    auto_split_stats=None,
):
    """依 Transcribe 標點斷句；可選擇啟用自動斷句切分長句。"""
    if not words:
        return []

    raw_segments = []
    current = []
    auto_split_count = 0

    def append_current_segment():
        nonlocal auto_split_count
        if not current:
            return
        word_groups = (
            split_word_items_by_rules(
                current,
                main_language=main_language,
                trigger_chars=auto_split_trigger_chars,
                min_part_chars=auto_split_min_chars,
            )
            if auto_split_enabled else [current.copy()]
        )
        auto_split_count += max(0, len(word_groups) - 1)
        for word_group in word_groups:
            sentence_text = join_subtitle_tokens(
                [item.get("text", "") for item in word_group]
            )
            sentence_text = normalize_subtitle_punctuation(sentence_text, main_language)
            if sentence_text:
                raw_segments.append({
                    "start_sec": float(word_group[0]["start_sec"]),
                    "end_sec": float(word_group[-1]["end_sec"]),
                    "text": traditionalize_text(sentence_text),
                    "_tokens": [str(item.get("text", "") or "") for item in word_group],
                    "_word_items": word_group.copy(),
                })
        current.clear()

    for word in words:
        token = str(word.get("text", "") or "")
        if not token.strip():
            continue

        current.append(word)
        context_text = "".join(str(item.get("text", "")) for item in current)
        boundary_marks = _subtitle_boundary_marks(main_language, context_text)
        if any(mark in token for mark in boundary_marks):
            append_current_segment()

    append_current_segment()

    clean_segments = [
        {"start_sec": seg["start_sec"], "end_sec": seg["end_sec"], "text": seg["text"]}
        for seg in raw_segments
    ]
    if isinstance(auto_split_stats, dict):
        auto_split_stats["additional_splits"] = auto_split_count

    return _apply_subtitle_time_adjustments(
        clean_segments,
        start_offset=start_offset,
        end_offset=end_offset,
        gap_threshold=gap_threshold,
    )


def polish_subtitle_lines(client, segments, proofreading_level, custom_rules, model, main_language="中文"):
    """用 Flash 做「文字」校稿，但禁止改變字幕行數與斷行；時間軸完全沿用 Python 產生的結果。"""
    if not segments:
        return segments
    if proofreading_level == "基本":
        rule = "只修正明顯錯字、同音誤字、專有名詞拼寫與口吃造成的文字錯誤；不要改寫語氣。"
    elif proofreading_level == "通順":
        rule = "修正錯字與明顯口語贅詞，讓每行自然易讀，但不要大幅改寫或增刪資訊。"
    else:
        rule = "修正錯字並將用詞調整為較正式、自然的繁體中文，但不要大幅改寫或增刪資訊。"

    numbered = "\n".join(f"{i+1}. {seg['text']}" for i, seg in enumerate(segments))
    prompt = (
        "你是影視字幕校稿器。請校對以下字幕。\n"
        f"校稿程度：{rule}\n"
        "硬性規則：\n"
        "1. 必須輸出 JSON array。\n"
        f"2. 必須剛好輸出 {len(segments)} 個字串，順序完全不變。\n"
        "3. 絕對不能合併、拆分、增加或刪除任何字幕行。\n"
        "4. 不要輸出編號、Markdown、說明文字。\n"
        "5. 保留英文產品名、型號、專有名詞的正確大小寫。\n"
        "6. 中文一律使用臺灣繁體中文；不要輸出簡體中文。\n"
        "7. 中文字幕維持目前簡潔風格，不主動補標點。\n"
        "8. 英文與韓文保留自然的詞間空格及必要標點；英文單字之間必須保留空格。\n"
        "9. 日文字幕通常不使用「、」「。」作為主要斷句標記；若語意適合斷開，優先直接換行。若同一行內需要原本逗號般的停頓，可使用空格取代，不要任意補上「、」。保留自然的「？」「！」「…」「〜」等語氣符號；不要為了補標點而改寫原文。\n"
        f"使用者自訂規則：\n{custom_rules.strip() if custom_rules else '無'}\n\n"
        "字幕如下：\n" + numbered
    )
    try:
        response = client.models.generate_content(
            model=FLASH_LITE_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(response_mime_type="application/json"),
        )
        data = json.loads(response.text or "[]")
        if isinstance(data, list) and len(data) == len(segments) and all(isinstance(x, str) for x in data):
            for seg, text in zip(segments, data):
                cleaned = re.sub(r"\s+", " ", str(text)).strip()
                if cleaned:
                    seg["text"] = traditionalize_text(cleaned)
            return segments
    except Exception:
        # 校稿失敗時保留原始 ASR 結果，不影響精確時間軸。
        pass
    return segments


def sec_to_srt_time(sec):
    total_ms = max(0, int(round(sec * 1000)))
    h = total_ms // 3600000
    m = (total_ms % 3600000) // 60000
    s = (total_ms % 60000) // 1000
    ms = total_ms % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def segments_to_srt(segments):
    lines = []
    for idx, seg in enumerate(segments, 1):
        lines.append(
            f"{idx}\n{sec_to_srt_time(seg['start_sec'])} --> "
            f"{sec_to_srt_time(seg['end_sec'])}\n{seg['text']}\n"
        )
    return "\n".join(lines)


def apply_simple_subtitle_rules(text, custom_rules):
    """只做安全的字串替換，不改變字幕行數/時間軸。"""
    result = text
    if not custom_rules:
        return result
    # 目前保留使用者常見的明確替換規則；複雜語意校稿不在 timestamp 模式直接改字，
    # 避免修改文字後與 word timestamp 失去對齊。
    replacements = {
        "妳": "你",
        "其它": "其他",
    }
    for old, new in replacements.items():
        result = result.replace(old, new)
    return result


def _v7_units_from_text(text):
    """將文字拆成可對齊的最小單位；中文以字為單位，英文/數字也以字元比對。"""
    return [c.lower() for c in str(text) if not c.isspace()]


def _v7_build_char_timeline(original_words):
    """把原始 word-level annotations 展開成字元時間軸，供重新校正使用。"""
    timeline = []
    for word in original_words or []:
        text = str(word.get("text", ""))
        chars = [c for c in text if not c.isspace()]
        if not chars:
            continue
        s = float(word.get("start_sec", 0.0))
        e = float(word.get("end_sec", s))
        dur = max(0.001, e - s)
        for i, ch in enumerate(chars):
            cs = s + dur * i / len(chars)
            ce = s + dur * (i + 1) / len(chars)
            timeline.append({"unit": ch.lower(), "start_sec": cs, "end_sec": ce})
    return timeline


def _v7_remap_edited_text(
    edited_text, original_words, original_segments=None,
    start_offset=0.0, end_offset=0.0, gap_threshold=0.0,
    unmatched_run_threshold=5,
):
    """
    以第一次 Transcribe 的字幕為基準做局部時間對應：
    - 完全相同的行直接沿用原始 IN/OUT。
    - 行數不變的文字微調，保留該行原始 IN/OUT。
    - 只有斷行／合併造成行數變化的區塊，才依原始逐字時間重新定位。
    - 不對整份字幕重新套用 offset 或 gap glue，避免未修改區域漂移。
    """
    import difflib

    baseline = [dict(x) for x in (original_segments or [])]
    new_lines = [x.strip() for x in str(edited_text).splitlines() if x.strip()]
    if not baseline or not new_lines:
        return [], 0, 0, "沒有可用的原始字幕基準資料。"

    old_lines = [str(x.get("text", "")).strip() for x in baseline]
    timeline = _v7_build_char_timeline(original_words)
    if not timeline:
        return [], 0, 0, "沒有可用的原始逐字時間資料。"

    old_units = [_v7_units_from_text(x) for x in old_lines]
    old_flat = [u for line in old_units for u in line]
    raw_units = [x["unit"] for x in timeline]

    # 將「初始字幕文字」對回原始 Transcribe 逐字時間。
    # OpenCC／校稿造成少量字形差異時，SequenceMatcher 仍可保留其餘對應。
    base_to_raw = {}
    base_matcher = difflib.SequenceMatcher(
        None, raw_units, old_flat, autojunk=False
    )
    for tag, i1, i2, j1, j2 in base_matcher.get_opcodes():
        if tag == "equal":
            for raw_i, base_i in zip(range(i1, i2), range(j1, j2)):
                base_to_raw[base_i] = raw_i
        elif tag == "replace" and i1 < i2 and j1 < j2:
            old_len, new_len = i2 - i1, j2 - j1
            for k in range(new_len):
                raw_i = i1 + min(
                    old_len - 1,
                    round(k * (old_len - 1) / max(1, new_len - 1)),
                )
                base_to_raw[j1 + k] = raw_i

    old_line_offsets = []
    cursor = 0
    for units in old_units:
        old_line_offsets.append((cursor, cursor + len(units)))
        cursor += len(units)

    matcher = difflib.SequenceMatcher(
        None, old_lines, new_lines, autojunk=False
    )
    result = []
    unmatched_count = 0
    estimated_count = 0

    def append_locked(old_index, text):
        seg = baseline[old_index]
        result.append({
            "start_sec": float(seg["start_sec"]),
            "end_sec": float(seg["end_sec"]),
            "text": text,
            "estimated": False,
            "unknown_text": False,
        })

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        old_count = i2 - i1
        new_count = j2 - j1

        if tag == "equal":
            for oi, nj in zip(range(i1, i2), range(j1, j2)):
                append_locked(oi, new_lines[nj])
            continue

        # 同樣行數且文字內容有變化：視為文字微調，保留各行時間。
        # 若區塊前後的連續文字完全相同，代表只是移動斷句位置，
        # 即使行數相同也必須依逐字時間重新切分。
        if old_count == new_count and old_count > 0:
            old_joined = "".join(unit for line_units in old_units[i1:i2] for unit in line_units)
            new_joined = "".join(
                unit for line in new_lines[j1:j2]
                for unit in _v7_units_from_text(line)
            )
            if old_joined != new_joined:
                for oi, nj in zip(range(i1, i2), range(j1, j2)):
                    append_locked(oi, new_lines[nj])
                continue

        if new_count == 0:
            # 刪除整行不需要產生字幕，也不應重排其他行的時間。
            continue

        if old_count == 0:
            # 全新插入的字幕沒有原始字級時間，只能局部估算。
            prev_end = float(baseline[i1 - 1]["end_sec"]) if i1 > 0 else None
            next_start = float(baseline[i1]["start_sec"]) if i1 < len(baseline) else None
            if prev_end is not None and next_start is not None:
                left, right = prev_end, max(prev_end + 0.05, next_start)
            elif prev_end is not None:
                left, right = prev_end, prev_end + 1.0
            elif next_start is not None:
                left, right = max(0.0, next_start - 1.0), next_start
            else:
                left, right = 0.0, 1.0
            duration = max(0.05, (right - left) / new_count)
            for k in range(new_count):
                s = left + k * duration
                e = left + (k + 1) * duration
                result.append({
                    "start_sec": s, "end_sec": e,
                    "text": new_lines[j1 + k],
                    "estimated": True, "unknown_text": True,
                })
                estimated_count += 1
                unmatched_count += len(_v7_units_from_text(new_lines[j1 + k]))
            continue

        # 行數有變化：只在這個區塊內做字級對應。
        old_block_units = [
            unit for line_units in old_units[i1:i2] for unit in line_units
        ]
        new_block_units = [
            unit for line in new_lines[j1:j2]
            for unit in _v7_units_from_text(line)
        ]
        block_matcher = difflib.SequenceMatcher(
            None, old_block_units, new_block_units, autojunk=False
        )
        new_to_old = {}
        for btag, bi1, bi2, bj1, bj2 in block_matcher.get_opcodes():
            if btag == "equal":
                for oi, nj in zip(range(bi1, bi2), range(bj1, bj2)):
                    new_to_old[nj] = oi
            elif btag == "replace" and bi1 < bi2 and bj1 < bj2:
                old_len, new_len = bi2 - bi1, bj2 - bj1
                for k in range(new_len):
                    oi = bi1 + min(
                        old_len - 1,
                        round(k * (old_len - 1) / max(1, new_len - 1)),
                    )
                    new_to_old[bj1 + k] = oi
            elif btag == "insert":
                unmatched_count += bj2 - bj1

        # 建立此區塊原始字元的時間，缺少直接對應時使用相鄰字元估算。
        block_base_start = old_line_offsets[i1][0]
        block_base_end = old_line_offsets[i2 - 1][1]
        old_to_time = {}
        for local_old in range(len(old_block_units)):
            global_old = block_base_start + local_old
            raw_i = base_to_raw.get(global_old)
            if raw_i is not None:
                old_to_time[local_old] = timeline[raw_i]

        def time_for_new(local_new):
            local_old = new_to_old.get(local_new)
            if local_old is not None and local_old in old_to_time:
                return old_to_time[local_old], False
            # 插入字元：在同一受影響區塊內，以最近可對應字元估算。
            candidates = [
                (abs(nj - local_new), nj, oi)
                for nj, oi in new_to_old.items()
                if oi in old_to_time
            ]
            if candidates:
                _, _, oi = min(candidates)
                return old_to_time[oi], True
            return None, True

        # 每一行先依其字元映射取得時間；再把整個區塊的外側邊界鎖在原始範圍。
        new_line_ranges = []
        pos = 0
        for line in new_lines[j1:j2]:
            length = len(_v7_units_from_text(line))
            new_line_ranges.append((pos, pos + length, line))
            pos += length

        block_start = float(baseline[i1]["start_sec"])
        block_end = float(baseline[i2 - 1]["end_sec"])
        local_segments = []
        for la, lb, line in new_line_ranges:
            mapped_times = []
            line_estimated = False
            for char_pos in range(la, lb):
                t, estimated = time_for_new(char_pos)
                if t is not None:
                    mapped_times.append(t)
                line_estimated = line_estimated or estimated
            if mapped_times:
                s = min(float(t["start_sec"]) for t in mapped_times)
                e = max(float(t["end_sec"]) for t in mapped_times)
            else:
                s, e = block_start, block_end
                line_estimated = True
            local_segments.append({
                "start_sec": s,
                "end_sec": e,
                "text": line,
                "estimated": line_estimated,
                "unknown_text": line_estimated,
            })

        if local_segments:
            # 第一行與最後一行保留原區塊的外側時間界線。
            local_segments[0]["start_sec"] = block_start
            local_segments[-1]["end_sec"] = block_end
            # 防止映射重疊；只在本次變動區塊內處理。
            for k in range(len(local_segments) - 1):
                if local_segments[k]["end_sec"] > local_segments[k + 1]["start_sec"]:
                    boundary = max(
                        local_segments[k]["start_sec"],
                        min(local_segments[k]["end_sec"], local_segments[k + 1]["end_sec"])
                    )
                    local_segments[k]["end_sec"] = boundary
                    local_segments[k + 1]["start_sec"] = boundary
            for seg in local_segments:
                if seg["end_sec"] <= seg["start_sec"]:
                    seg["end_sec"] = seg["start_sec"] + 0.05
                if seg["estimated"]:
                    estimated_count += 1
                result.append(seg)

    if not result:
        return [], unmatched_count, estimated_count, "編輯後沒有可產生的字幕行。"

    return result, unmatched_count, estimated_count, None


def _v7_line_structure_changed(old_text, new_text):
    """只比較行數與每行文字，不把單純錯字修改視為需要再次校正。"""
    old_lines = [x.strip() for x in str(old_text).splitlines() if x.strip()]
    new_lines = [x.strip() for x in str(new_text).splitlines() if x.strip()]
    return len(old_lines) != len(new_lines)


def sec_to_human(sec):
    m = int(sec // 60)
    s = int(sec % 60)
    return f"{m}:{s:02d}"


# -----------------------------
# API Key / 主介面
# -----------------------------
if not api_key:
    st.warning(
        "👈 請先在左側欄位輸入您的 **Gemini API Key** 才能解鎖完整功能。"
    )
else:
    client = genai.Client(api_key=api_key)

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.subheader("🎧 音訊輸入來源")
        input_tab1, input_tab2 = st.tabs(["🎙️ 現場錄音", "📂 上傳音訊檔"])

        audio_bytes = None
        audio_name = "recording.wav"
        audio_mime_type = "audio/wav"
        audio_format = "wav"
        is_live_recording = False

        with input_tab1:
            audio_file = st.audio_input("點擊下方麥克風圖示開始錄音")
            if audio_file is not None:
                audio_bytes = audio_file.read()
                audio_name = "recording.wav"
                audio_mime_type, audio_format = guess_mime_and_format(audio_name, True)
                is_live_recording = True
                r_col1, r_col2 = st.columns([2, 1], vertical_alignment="center")
                with r_col1:
                    st.success("✅ 錄音完成！")
                with r_col2:
                    st.download_button(
                        label="💾 下載錄音檔",
                        data=audio_bytes,
                        file_name="recording.wav",
                        mime="audio/wav",
                        use_container_width=True,
                    )

        with input_tab2:
            uploaded_file = st.file_uploader(
                "上傳音訊檔", type=["mp3", "wav", "m4a", "aac", "ogg", "flac", "aiff", "opus", "webm"]
            )
            if uploaded_file is not None:
                audio_bytes = uploaded_file.read()
                audio_name = uploaded_file.name
                audio_mime_type, audio_format = guess_mime_and_format(audio_name)
                is_live_recording = False
                st.success(f"✅ 已成功載入音訊檔：{uploaded_file.name}")

        # 音檔一旦更換，清除上一個檔案的字幕、校正提示與下載狀態。
        audio_signature = None
        if audio_bytes is not None:
            audio_signature = hashlib.sha256(
                audio_bytes[:65536] + audio_bytes[-65536:] + str(len(audio_bytes)).encode() + str(audio_name).encode()
            ).hexdigest()
        previous_audio_signature = st.session_state.get("audio_signature")
        if audio_signature and previous_audio_signature and audio_signature != previous_audio_signature:
            for key in [
                "editable_text", "editable_text_widget", "srt_data", "subtitle_words",
                "subtitle_segments", "subtitle_original_segments", "subtitle_original_text", "subtitle_last_calibrated_text",
                "subtitle_confirmed_text", "subtitle_unmatched_tokens", "subtitle_unknown_segments",
                "subtitle_download_remap_error", "subtitle_raw_transcribe_chunks", "match_ptr",
            ]:
                st.session_state.pop(key, None)
        if audio_signature:
            st.session_state["audio_signature"] = audio_signature

        sample_rules = (
            "- 影片/音檔背景與語言：本音檔為繁體中文，夾雜少量英文科技名詞。講者為台灣人，請使用台灣慣用語與在地化譯名。\n"
            "- 語氣與贅字過濾：請徹底過濾口語贅字（如：然後、呃、就是說）。\n"
            "- 專有名詞與人名/地名對照：例如：「小明」不要寫成「小名」、「Kimi」不要寫成「奇米」、「汐止」不要寫成「西紙」。\n"
            "- 用詞替換與錯別字糾正：例如：將所有「妳」統一改為「你」、「其它」替換為「其他」、副詞統一使用「地」取代「的」。\n"
            "- 其他自訂規則：這是一部關於科技產品開箱的影片，請確保所有英文縮寫與型號（如 OLED、RTX 5090）維持大寫。"
        )

        with st.expander("🛠️ 自訂規則與詞彙表", expanded=False):
            if task_mode == "逐字稿" and output_mode == "影視字幕":
                st.warning(
                    "⚠️ **影視字幕提醒：** 自訂規則建議僅用於人名、地名、專有名詞或用語替換；大幅改寫文字可能影響時間校正。"
                )
            else:
                st.caption("在此輸入專有名詞、特定錯別字糾正規則或背景說明，AI 進行任何處理時皆會納入考量。")
            load_sample = st.checkbox("📝 載入參考範例（勾選後自動帶入下方）", value=False)
            initial_rules_text = sample_rules if load_sample else ""
            if "custom_rules_input" not in st.session_state:
                st.session_state["custom_rules_input"] = initial_rules_text

            st.text_area(
                "自訂規則內容",
                height=160,
                placeholder="若有特殊專有名詞、錯別字校正或背景說明，可在此輸入...",
                key="custom_rules_input",
            )

            custom_rules_input = st.session_state["custom_rules_input"]

        transcribe_btn = False
        if audio_bytes is not None:
            st.markdown("---")
            transcribe_btn = st.button("✨ 開始 AI 處理", type="primary", use_container_width=True)

    with col2:
        st.subheader("📝 輸出結果")

        subtitle_editor_mode = False
        if task_mode == "逐字稿" and output_mode == "影視字幕" and st.session_state.get("editable_text", ""):
            subtitle_editor_mode = st.checkbox("🖥️ 編輯模式", value=st.session_state.get("subtitle_editor_mode", False), key="subtitle_editor_mode")
            if subtitle_editor_mode:
                st.markdown(
                    """<style>
                    textarea[aria-label="處理結果"] {
                        min-height: 68vh !important;
                        font-size: 18px !important;
                        line-height: 1.75 !important;
                    }
                    [data-testid="stTextInput"] input {
                        font-size: 17px !important;
                    }
                    </style>""",
                    unsafe_allow_html=True,
                )

        if "editable_text" not in st.session_state:
            st.session_state["editable_text"] = ""
        if "srt_data" not in st.session_state:
            st.session_state["srt_data"] = ""
        if "subtitle_words" not in st.session_state:
            st.session_state["subtitle_words"] = []
        if "subtitle_segments" not in st.session_state:
            st.session_state["subtitle_segments"] = []
        if "subtitle_original_text" not in st.session_state:
            st.session_state["subtitle_original_text"] = ""
        if "subtitle_last_calibrated_text" not in st.session_state:
            st.session_state["subtitle_last_calibrated_text"] = ""
        if "subtitle_unmatched_tokens" not in st.session_state:
            st.session_state["subtitle_unmatched_tokens"] = 0
        if "subtitle_unknown_segments" not in st.session_state:
            st.session_state["subtitle_unknown_segments"] = 0

        if audio_bytes is not None and transcribe_btn:
            # ---------------------------------------------------------
            # 影視字幕：專用 Transcribe + word timestamps + Python SRT
            # ---------------------------------------------------------
            if task_mode == "逐字稿" and output_mode == "影視字幕":
                with st.spinner("🎬 正在建立精確時間軸…"):
                    try:
                        progress = st.progress(0)
                        status = st.empty()
                        raw_transcribe_chunks = []
                        words, chunk_count, fallback_used = transcribe_with_timestamps(
                            client,
                            audio_bytes,
                            audio_format,
                            progress_bar=progress,
                            status_box=status,
                            raw_transcribe_chunks=raw_transcribe_chunks,
                        )
                        status.empty()
                        progress.empty()

                        if not words:
                            raise RuntimeError("Transcribe 沒有回傳可用的 word-level timestamps。")

                        auto_split_stats = {}
                        segments = build_subtitle_segments(
                            words,
                            main_language=subtitle_main_language,
                            start_offset=srt_start_offset,
                            end_offset=srt_end_offset,
                            gap_threshold=srt_gap_threshold,
                            client=client,
                            auto_split_enabled=auto_split_enabled,
                            auto_split_trigger_chars=auto_split_trigger_chars,
                            auto_split_min_chars=auto_split_min_chars,
                            auto_split_stats=auto_split_stats,
                        )
                        if not segments:
                            raise RuntimeError("已取得音訊辨識結果，但沒有成功產生字幕內容。")
                        # 先做確定性的字串修正，再讓 Flash「只校稿、不改行數」。
                        for seg in segments:
                            seg["text"] = apply_simple_subtitle_rules(seg["text"], custom_rules_input)
                        segments = polish_subtitle_lines(
                            client, segments, proofreading_level, custom_rules_input, FLASH_LITE_MODEL, subtitle_main_language
                        )
                        # 最後做一次確定性的語言標點整理，避免 Flash 又補回中文／日文的、。
                        for seg in segments:
                            seg["text"] = normalize_subtitle_punctuation(seg["text"], subtitle_main_language)

                        srt_data = segments_to_srt(segments)
                        clean_text = "\n".join(seg["text"] for seg in segments)
                        st.session_state["editable_text"] = clean_text
                        st.session_state["editable_text_widget"] = clean_text
                        st.session_state["srt_data"] = srt_data
                        st.session_state["subtitle_words"] = words
                        st.session_state["subtitle_raw_transcribe_chunks"] = raw_transcribe_chunks
                        st.session_state["subtitle_segments"] = segments
                        # 保留第一次 Transcribe 完成後的字幕時間基準，後續編輯永遠不覆寫。
                        st.session_state["subtitle_original_segments"] = [
                            dict(seg) for seg in segments
                        ]
                        st.session_state["subtitle_original_text"] = clean_text
                        st.session_state["subtitle_last_calibrated_text"] = clean_text
                        st.session_state["subtitle_confirmed_text"] = clean_text
                        st.session_state["subtitle_unmatched_tokens"] = 0
                        st.session_state["subtitle_unknown_segments"] = 0
                        st.session_state["match_ptr"] = 0

                        if fallback_used:
                            st.warning("⚠️ 字幕已建立，但部分時間點可能需要人工確認。")
                        else:
                            st.success("✅ 已成功建立字幕檔")
                        if auto_split_enabled:
                            st.info(
                                f"✂️ 已為超過 {auto_split_trigger_chars} 字的長句自動新增 "
                                f"{auto_split_stats.get('additional_splits', 0)} 個斷句點。"
                            )
                        else:
                            st.info(
                                "✂️ 目前未啟用自動斷句；若有過長句子，可使用「📝 長句批次斷句」手動調整。"
                            )
                    except Exception as e:
                        st.error(f"影視字幕處理失敗：{e}")

            # ---------------------------------------------------------
            # 其他模式：維持原本 Gemini Flash 工作流程
            # ---------------------------------------------------------
            else:
                if task_mode == "逐字稿":
                    if output_mode == "文章段落":
                        format_instruction = "3. 排版風格：請以完整的文章段落呈現，不要過度頻繁斷行或條列，就像在寫一篇流暢的文章一樣。"
                    else:  # 對話分行
                        format_instruction = (
                            "3. 排版風格（對話分行模式）：\n"
                            " - 請以清晰的對話或語句段落分行為主。\n"
                            " - 強制斷行要求：每當語氣轉換、意思告一段落、話題切換或不同句子交替時，必須經常換行。\n"
                            " - 請加上適當且正確的標點符號。"
                        )
                    task_instruction = (
                        "請將這段語音轉錄成文字。要求：\n"
                        "1. 【絕對禁令】：絕對不要輸出任何前言、後記、寒暄、說明，只能輸出轉錄結果本身！\n"
                        "2. 自動略過無意義的口語贅字、助詞與重複語句。\n"
                        "3. 完美支援並對應中文、英文、日文、韓文或其他語言夾雜。\n"
                        f"{format_instruction}"
                    )
                elif task_mode == "會議記錄與摘要":
                    if output_mode == "文章段落":
                        format_instruction = "排版要求：請以流暢的敘述性文章段落來撰寫會議摘要與記錄。"
                    else:
                        format_instruction = "排版要求：請使用結構化大綱（善用主標題與子標題）將會議的主旨、討論焦點與最終決議清晰區隔。"
                    task_instruction = f"請分析這段語音內容，產出專業的會議記錄與核心摘要。\n{format_instruction}"
                else:
                    if output_mode == "項目符號 (Bullet points)":
                        format_instruction = "排版要求：請以清晰的項目符號 (Bullet points) 條列出具體待辦事項。"
                    elif output_mode == "數字序號 (1, 2, 3...)":
                        format_instruction = "排版要求：請使用數字序號 (1, 2, 3...) 依序排列需要執行的任務與優先順序。"
                    else:
                        format_instruction = "排版要求：請以步驟流程（可使用箭頭符號 ➔ 串接）來呈現各個步驟的前後順序與執行細節。"
                    task_instruction = f"請分析這段語音內容，萃取出所有需要執行的行動清單 (Action Items)。\n{format_instruction}"

                if proofreading_level == "基本":
                    proofreading_instruction = "\n智慧校稿規則（基本）：僅將語音轉錄中的停頓、口吃、講錯之處進行修正，其餘大致保持原本原汁原味的口語內容。"
                elif proofreading_level == "通順":
                    proofreading_instruction = "\n智慧校稿規則（通順）：請修飾話中過多的重複用詞與口語習慣，並注意句子間的邏輯與連接詞使語意更明確。"
                else:
                    proofreading_instruction = "\n智慧校稿規則（正式）：此為正式演講或書面發表水準。除了具備「通順」的邏輯與語意優化外，請將過度口語、輕鬆的表達方式替換為適合正式場合的用詞。"

                emoji_instruction = ""
                if use_emoji:
                    if emoji_level == "少量":
                        emoji_instruction = "\nEmoji 規則：請在關鍵段落或句尾適度點綴少量（1-2個）相符的 Emoji。"
                    elif emoji_level == "中等":
                        emoji_instruction = "\nEmoji 規則：請在適當的句子、情緒轉折或重點項目旁加入 Emoji。"
                    else:
                        emoji_instruction = "\nEmoji 規則：請充分且豐富地在各段落與情緒處加入 Emoji。"

                custom_rules_section = ""
                if custom_rules_input.strip():
                    custom_rules_section = f"\n\n【使用者自訂規則與詞彙表（請務必嚴格遵守以下所有條件）】:\n{custom_rules_input.strip()}"
                final_prompt = task_instruction + proofreading_instruction + emoji_instruction + custom_rules_section

                with st.spinner("🎧 AI 處理中..."):
                    try:
                        response = client.models.generate_content(
                            model=FLASH_LITE_MODEL,
                            contents=[
                                final_prompt,
                                types.Part.from_bytes(data=audio_bytes, mime_type=audio_mime_type),
                            ],
                        )
                        result_text = response.text or ""
                        if not result_text.strip():
                            raise RuntimeError("AI 沒有回傳可用的文字結果。")
                        st.session_state["editable_text"] = result_text
                        st.session_state["editable_text_widget"] = result_text
                        st.session_state["srt_data"] = ""
                        st.session_state["match_ptr"] = 0
                        st.success("✅ 已完成處理")
                    except Exception as e:
                        st.error(f"發生錯誤：{e}")

        # 影視字幕專用輔助工具列（位於尋找與取代上方）
        if task_mode == "逐字稿" and output_mode == "影視字幕" and st.session_state.get("subtitle_words"):
            tool_col1, tool_col2 = st.columns(2)
            with tool_col1:
                if st.button(
                    "📝 長句批次斷句",
                    help="挑出過長的字幕逐句檢視，手動按 Enter 斷句。",
                    use_container_width=True,
                ):
                    _clear_batch_split_state()
                    _render_batch_split_dialog(subtitle_main_language)
                elif st.session_state.get("batch_split_started"):
                    _render_batch_split_dialog(subtitle_main_language)
            with tool_col2:
                if st.button(
                    "🔄 依設定重新自動斷句",
                    help="套用左側最新的字幕與斷句設定重新切分，不會重新辨識音檔，但會覆蓋目前文字區的修改。",
                    use_container_width=True,
                ):
                    with st.spinner("🔄 正在依目前設定重新斷句…"):
                        cached_words = st.session_state.get("subtitle_words", [])
                        re_split_stats = {}
                        new_segments = build_subtitle_segments(
                            cached_words,
                            main_language=subtitle_main_language,
                            start_offset=srt_start_offset,
                            end_offset=srt_end_offset,
                            gap_threshold=srt_gap_threshold,
                            client=client,
                            auto_split_enabled=auto_split_enabled,
                            auto_split_trigger_chars=auto_split_trigger_chars,
                            auto_split_min_chars=auto_split_min_chars,
                            auto_split_stats=re_split_stats,
                        )
                        for seg in new_segments:
                            seg["text"] = apply_simple_subtitle_rules(seg["text"], custom_rules_input)
                        new_segments = polish_subtitle_lines(
                            client, new_segments, proofreading_level, custom_rules_input, FLASH_LITE_MODEL, subtitle_main_language
                        )
                        for seg in new_segments:
                            seg["text"] = normalize_subtitle_punctuation(seg["text"], subtitle_main_language)

                        new_clean_text = "\n".join(seg["text"] for seg in new_segments)
                        st.session_state["editable_text"] = new_clean_text
                        st.session_state["editable_text_widget"] = new_clean_text
                        st.session_state["srt_data"] = segments_to_srt(new_segments)
                        st.session_state["subtitle_segments"] = new_segments
                        st.session_state["subtitle_original_segments"] = [dict(seg) for seg in new_segments]
                        st.session_state["subtitle_original_text"] = new_clean_text
                        st.session_state["subtitle_last_calibrated_text"] = new_clean_text
                        st.session_state["subtitle_confirmed_text"] = new_clean_text
                        st.session_state["subtitle_unmatched_tokens"] = 0
                        st.session_state["subtitle_unknown_segments"] = 0
                        st.session_state["subtitle_download_remap_error"] = ""
                        st.session_state["batch_split_started"] = False
                        st.session_state["match_ptr"] = 0
                        st.rerun()

        # 尋找與取代工具
        with st.expander("🔍 尋找與取代", expanded=False):
            f_col1, f_col2 = st.columns(2)
            with f_col1:
                find_text = st.text_input("尋找字串", key="find_input")
            with f_col2:
                replace_text = st.text_input("取代為", key="replace_input")

            current_text = st.session_state["editable_text"]
            if find_text and find_text in current_text:
                matches = [m.start() for m in re.finditer(re.escape(find_text), current_text)]
                total_matches = len(matches)

                if "match_ptr" not in st.session_state:
                    st.session_state["match_ptr"] = 0

                if st.session_state["match_ptr"] >= total_matches:
                    st.session_state["match_ptr"] = 0

                ptr = st.session_state["match_ptr"]

                start_idx = matches[ptr]
                snippet_start = max(0, start_idx - 15)
                snippet_end = min(len(current_text), start_idx + len(find_text) + 15)
                snippet = current_text[snippet_start:snippet_end].replace("\n", " ")

                st.caption(f"找到 {total_matches} 個符合（目前第 {ptr + 1} 個）｜ 📍 前後文預覽：`...{snippet}...`")

                b1, b2, b3, b4 = st.columns(4)
                with b1:
                    if st.button("⬅️ 上一個", use_container_width=True):
                        st.session_state["match_ptr"] = (ptr - 1) % total_matches
                        st.rerun()
                with b2:
                    if st.button("➡️ 下一個", use_container_width=True):
                        st.session_state["match_ptr"] = (ptr + 1) % total_matches
                        st.rerun()
                with b3:
                    if st.button("✨ 取代", use_container_width=True):
                        end_idx = start_idx + len(find_text)
                        new_text = current_text[:start_idx] + replace_text + current_text[end_idx:]
                        st.session_state["editable_text"] = new_text
                        st.session_state["editable_text_widget"] = new_text
                        st.success("已取代目前項目！")
                        st.rerun()
                with b4:
                    if st.button("💥 全部取代", use_container_width=True):
                        new_text = current_text.replace(find_text, replace_text)
                        st.session_state["editable_text"] = new_text
                        st.session_state["editable_text_widget"] = new_text
                        st.success("已全部取代！")
                        st.rerun()
            elif find_text:
                st.caption("找不到符合的字串")

        if "editable_text" not in st.session_state:
            st.session_state["editable_text"] = ""

        if "editable_text_widget" not in st.session_state:
            st.session_state["editable_text_widget"] = st.session_state["editable_text"]

        st.text_area(
            "處理結果",
            height=320,
            key="editable_text_widget",
        )

        st.session_state["editable_text"] = st.session_state["editable_text_widget"]

        # 影視字幕：修改後先按「確認修改」再更新時間軸，避免下載到舊版 SRT。
        if task_mode == "逐字稿" and output_mode == "影視字幕" and st.session_state["subtitle_words"]:
            if "subtitle_confirmed_text" not in st.session_state:
                st.session_state["subtitle_confirmed_text"] = st.session_state.get("subtitle_last_calibrated_text", "")

            current_edited = st.session_state.get("editable_text", "")
            confirmed_text = st.session_state.get("subtitle_confirmed_text", "")
            subtitle_dirty = current_edited != confirmed_text

            if subtitle_dirty:
                st.session_state["subtitle_download_remap_error"] = st.session_state.get("subtitle_download_remap_error", "")
                st.info("💡 **請先按「確認修改」，再下載字幕檔。**")

            confirm_clicked = st.button(
                "✓ 確認修改",
                type="primary" if subtitle_dirty else "secondary",
                use_container_width=True,
                disabled=not subtitle_dirty,
            )
            if confirm_clicked:
                remapped, unmatched, unknown_count, remap_error = _v7_remap_edited_text(
                    current_edited,
                    st.session_state.get("subtitle_words", []),
                    original_segments=st.session_state.get("subtitle_original_segments", []),
                    # 初始字幕已經套用過滑桿；局部重算不可再次套用，避免累積偏移。
                    start_offset=0.0,
                    end_offset=0.0,
                    gap_threshold=0.0,
                    unmatched_run_threshold=5,
                )
                st.session_state["subtitle_download_remap_error"] = remap_error or ""
                st.session_state["subtitle_unmatched_tokens"] = unmatched
                st.session_state["subtitle_unknown_segments"] = unknown_count
                if remapped:
                    st.session_state["subtitle_segments"] = remapped
                    st.session_state["srt_data"] = segments_to_srt(remapped)
                    st.session_state["subtitle_confirmed_text"] = current_edited
                    st.session_state["subtitle_last_calibrated_text"] = current_edited
                st.rerun()

            if not subtitle_dirty:
                st.caption("已確認修改，可下載最新 SRT。")

            remap_error = st.session_state.get("subtitle_download_remap_error", "")
            unknown_count = st.session_state.get("subtitle_unknown_segments", 0)
            unmatched = st.session_state.get("subtitle_unmatched_tokens", 0)
            if remap_error:
                st.warning("⚠️ 時間校正未能完整對應，字幕仍可下載；部分時間點可能需要手動調整。")
            elif unknown_count:
                st.warning("⚠️ 部分字幕無法完全對應原始時間，已暫時估算；下載後建議手動確認。")
            elif unmatched:
                st.info("ℹ️ 少量新增或修改文字無法完全對應原始時間，已採鄰近時間估算。")

        # 下載按鈕區
        if st.session_state["editable_text"]:

            # 判斷是否提供 Markdown 下載
            markdown_enabled = (
                (task_mode == "逐字稿" and output_mode == "文章段落")
                or
                (task_mode == "會議記錄與摘要" and output_mode in ["文章段落", "結構化大綱"])
                or
                (task_mode == "重點行動清單" and output_mode in [
                    "項目符號 (Bullet points)",
                    "數字序號 (1, 2, 3...)",
                ])
            )

            # 影視字幕：TXT + SRT
            if task_mode == "逐字稿" and output_mode == "影視字幕" and st.session_state["srt_data"]:

                b_col1, b_col2, b_col3 = st.columns([1, 1, 1])

                with b_col1:
                    st.caption(f"目前字數：{len(st.session_state['editable_text'])} 字")

                with b_col2:
                    st.download_button(
                        label="💾 下載純文字 (.txt)",
                        data=st.session_state["editable_text"],
                        file_name="subtitle_text.txt",
                        mime="text/plain",
                        use_container_width=True,
                    )

                with b_col3:
                    srt_confirmed = (
                        st.session_state.get("subtitle_confirmed_text", "")
                        == st.session_state.get("editable_text", "")
                    )

                    st.download_button(
                        label="🎞️ 下載字幕檔 (.srt)",
                        data=st.session_state["srt_data"],
                        file_name="subtitles.srt",
                        mime="application/x-subrip",
                        use_container_width=True,
                        disabled=not srt_confirmed,
                    )

                raw_chunks = st.session_state.get("subtitle_raw_transcribe_chunks", [])
                if raw_chunks:
                    raw_json = json.dumps(
                        {
                            "model": TRANSCRIBE_MODEL,
                            "chunk_count": len(raw_chunks),
                            "chunks": raw_chunks,
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                    # st.download_button(
                    #     label="🧾 下載 Transcribe 原始資料 (.json)",
                    #     data=raw_json,
                    #     file_name="transcribe_raw.json",
                    #     mime="application/json",
                    #     use_container_width=True,
                    #     help="包含每個音訊分段的完整 Transcribe 回應與分段起始偏移，可用於檢查逐字時間標註。",
                    # )

            # 一般模式：TXT +（視情況）Markdown
            else:

                if markdown_enabled:
                    b_col1, b_col2, b_col3 = st.columns([1, 1, 1])

                    with b_col1:
                        st.caption(f"目前字數：{len(st.session_state['editable_text'])} 字")

                    with b_col2:
                        st.download_button(
                            label="💾 下載 TXT",
                            data=st.session_state["editable_text"],
                            file_name="ai_transcript_result.txt",
                            mime="text/plain",
                            use_container_width=True,
                        )

                    with b_col3:
                        st.download_button(
                            label="💾 下載 Markdown (.md)",
                            data=st.session_state["editable_text"],
                            file_name="ai_transcript_result.md",
                            mime="text/markdown",
                            use_container_width=True,
                        )

                else:
                    b_col1, b_col2 = st.columns([1, 1])

                    with b_col1:
                        st.caption(f"目前字數：{len(st.session_state['editable_text'])} 字")

                    with b_col2:
                        st.download_button(
                            label="💾 下載 TXT",
                            data=st.session_state["editable_text"],
                            file_name="ai_transcript_result.txt",
                            mime="text/plain",
                            use_container_width=True,
                        )