import os
import time
from app.utils.subtitle import ExportSettings, SubtitleExporter, RealTimePipeline


def main():
    settings = ExportSettings.from_env()
    # For demo, keep rotation small
    settings.rotate_max_segments = int(os.getenv("DEMO_ROTATE_MAX_SEGMENTS", "3"))
    settings.base_filename = os.getenv("DEMO_BASE_FILENAME", "demo")
    settings.timestamped_filenames = False

    pipeline = RealTimePipeline(SubtitleExporter(settings))

    segments = [
        {"start": 0.0, "end": 1.0, "text": "Hello", "translation": "Bonjour"},
        {"start": 1.0, "end": 2.0, "text": "World", "translation": "Monde"},
        {"start": 2.0, "end": 3.0, "text": "How are you?", "translation": "Comment ça va ?"},
        {"start": 3.0, "end": 4.0, "text": "Fine", "translation": "Bien"},
    ]

    for seg in segments:
        pipeline.handle_segment(seg)
        time.sleep(0.05)

    pipeline.close()
    print("Demo export complete. Check the exports directory.")


if __name__ == "__main__":
    main()
