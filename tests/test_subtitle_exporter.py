import json
import os
from tempfile import TemporaryDirectory

from app.utils.subtitle import ExportSettings, SubtitleExporter


def read(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def test_srt_formatting_basic():
    with TemporaryDirectory() as tmpdir:
        settings = ExportSettings(
            enable_srt=True,
            enable_jsonl=False,
            output_dir=tmpdir,
            base_filename="testsession",
            rotate_max_segments=100,
            srt_mode="both",
            low_latency_flush=True,
            timestamped_filenames=False,
        )
        exporter = SubtitleExporter(settings)
        exporter.add_segment({"start": 0.0, "end": 2.345, "text": "Hello", "translation": "Bonjour"})
        exporter.add_segment({"start": 2.346, "end": 5.0, "text": "World", "translation": "Monde"})
        exporter.close()

        srt_path = os.path.join(tmpdir, "testsession.srt")
        assert os.path.exists(srt_path)
        content = read(srt_path)
        expected = (
            "1\n"
            "00:00:00,000 --> 00:00:02,345\n"
            "Hello\n"
            "Bonjour\n\n"
            "2\n"
            "00:00:02,346 --> 00:00:05,000\n"
            "World\n"
            "Monde\n\n"
        )
        assert content == expected


def test_file_rotation_srt_and_jsonl():
    with TemporaryDirectory() as tmpdir:
        settings = ExportSettings(
            enable_srt=True,
            enable_jsonl=True,
            output_dir=tmpdir,
            base_filename="rotate",
            rotate_max_segments=2,
            srt_mode="original",
            low_latency_flush=True,
            timestamped_filenames=False,
        )
        exporter = SubtitleExporter(settings)

        exporter.add_segment({"start": 0.0, "end": 1.0, "text": "A"})
        exporter.add_segment({"start": 1.0, "end": 2.0, "text": "B"})
        # Should rotate here before writing the next
        exporter.add_segment({"start": 2.0, "end": 3.0, "text": "C"})
        exporter.close()

        srt1 = os.path.join(tmpdir, "rotate.srt")
        srt2 = os.path.join(tmpdir, "rotate.part2.srt")
        jsonl1 = os.path.join(tmpdir, "rotate.jsonl")
        jsonl2 = os.path.join(tmpdir, "rotate.part2.jsonl")

        assert os.path.exists(srt1)
        assert os.path.exists(jsonl1)
        assert os.path.exists(srt2)
        assert os.path.exists(jsonl2)

        srt1_content = read(srt1)
        srt2_content = read(srt2)

        assert srt1_content == (
            "1\n00:00:00,000 --> 00:00:01,000\nA\n\n"
            "2\n00:00:01,000 --> 00:00:02,000\nB\n\n"
        )
        assert srt2_content == (
            "1\n00:00:02,000 --> 00:00:03,000\nC\n\n"
        )

        # Check JSONL file rotation line count and content keys
        with open(jsonl1, "r", encoding="utf-8") as f:
            lines1 = [json.loads(l) for l in f if l.strip()]
        with open(jsonl2, "r", encoding="utf-8") as f:
            lines2 = [json.loads(l) for l in f if l.strip()]

        assert len(lines1) == 2
        assert len(lines2) == 1
        for line in lines1 + lines2:
            assert set(["segment_index", "file_index", "start", "end", "text", "translation", "language", "speaker", "metadata", "written_at"]).issubset(line.keys())
