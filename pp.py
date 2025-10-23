

import os
import yt_dlp
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from transformers import pipeline

# Try to import whisper, but make it optional
try:
    import whisper
    WHISPER_AVAILABLE = True
except ImportError:
    WHISPER_AVAILABLE = False
    print("Warning: Whisper not available. Audio transcription will be skipped.")

# ---------- STEP 1: Extract Video ID ----------
def extract_video_id(url: str):
    if "v=" in url:
        return url.split("v=")[1].split("&")[0]
    elif "youtu.be/" in url:
        return url.split("youtu.be/")[1].split("?")[0]
    else:
        raise ValueError("Invalid YouTube URL")

# ---------- STEP 2: Try to Get Transcript ----------
def get_transcript(video_id):
    try:
        api = YouTubeTranscriptApi()
        transcript = api.fetch(video_id)
        text = " ".join([snippet.text for snippet in transcript.snippets])
        return text
    except TranscriptsDisabled:
        return None
    except Exception as e:
        print("Transcript not available:", e)
        return None

# ---------- STEP 3: If No Transcript, Use Whisper ----------
def transcribe_with_whisper(url):
    if not WHISPER_AVAILABLE:
        print("Error: Whisper is not available. Cannot transcribe audio.")
        return None
    
    ydl_opts = {'format': 'bestaudio/best', 'outtmpl': 'audio.%(ext)s'}
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        audio_file = ydl.prepare_filename(info)
    
    model = whisper.load_model("base")
    result = model.transcribe(audio_file)
    os.remove(audio_file)  # clean up
    return result["text"]

# ---------- STEP 4: Summarize or Analyze ----------
def summarize_text(text):
    summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
    summary = summarizer(text, max_length=150, min_length=50, do_sample=False)
    return summary[0]["summary_text"]

# ---------- MAIN ----------
def analyze_video(url):
    video_id = extract_video_id(url)
    print("🔹 Extracting content for:", video_id)
    
    transcript = get_transcript(video_id)
    if not transcript:
        print("⚠️ No subtitles found, using Whisper to transcribe audio...")
        transcript = transcribe_with_whisper(url)
        if not transcript:
            print("❌ Unable to get transcript or transcribe audio. Exiting.")
            return
    
    # Save transcript
    os.makedirs("data", exist_ok=True)
    with open("data/transcript.txt", "w", encoding="utf-8") as f:
        f.write(transcript)
    
    print("🧠 Summarizing content...")
    summary = summarize_text(transcript[:4000])  # summarizing first part
    
    with open("data/summary.txt", "w", encoding="utf-8") as f:
        f.write(summary)
    
    print("\n✅ Summary:\n", summary)

# ---------- RUN ----------
if __name__ == "__main__":
    video_url = input("Enter YouTube video URL: ")
    analyze_video(video_url)
