"""Exercise library reads without starting Comfy or importing Suite models."""
import json
from io import BytesIO
from pathlib import Path
from PIL import Image, PngImagePlugin
import sys
import tempfile
import types
import unittest

PACKAGE = types.ModuleType("sdmlx_prompt_browser_fixture")
PACKAGE.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules[PACKAGE.__name__] = PACKAGE
from sdmlx_prompt_browser_fixture.prompt_browser import PAGE_SIZE, PREVIEW_BYTES, browse, gallery, load, trash_text
from sdmlx_prompt_browser_fixture.prompt_image import image_prompts


def png_choices(graph, saved=(), *, workflow=False, path=None):
    info = PngImagePlugin.PngInfo()
    info.add_text("workflow" if workflow else "prompt", json.dumps(graph))
    with BytesIO() as stream:
        Image.new("RGB", (2, 2)).save(stream, "PNG", pnginfo=info)
        stream.seek(0)
        return image_prompts(stream, saved, path)["choices"]


def node(kind, **inputs):
    return {"class_type": kind, "inputs": inputs}


class PromptLibraryTests(unittest.TestCase):
    def test_sampler_positive_first_across_switches_duplicates_and_other_saved_texts(self):
        graph = {
            "1": node("CLIPTextEncode", text="negative"),
            "2": node("PromptHelper", prompt="selected"),
            "3": node("SDMLX_LoadPrompt", prompt="2", prompt_1="old", prompt_2="selected"),
            "4": node("Switch any [Crystools]", boolean=False, on_false=["3", 0], on_true=["1", 0]),
            "5": node("SaveText", text=["4", 0], filename_prefix="text/run", format="txt"),
            "6": node("SDMLX_CLIPTextEncode", text=["5", 0]),
            "7": node("SDMLX_KSampler", positive=["6", 0], negative=["1", 0]),
            "8": node("SaveImage", images=["7", 0]),
        }
        other = {"path":"text/log_00001.txt", "text":"notes", "label":"job notes"}
        for choices in (png_choices(graph), png_choices(graph, [other])):
            self.assertEqual(choices[0]["text"], "selected")
            self.assertTrue(choices[0]["label"].startswith("Positive"))
            self.assertEqual(sum(c["text"] == "selected" for c in choices), 1)
            self.assertIn("negative", [c["text"] for c in choices])
        graph["4"] = node("ComfySwitchNode", switch=True, on_true=["9", 0], on_false=["3", 0])
        graph["9"] = node("SDMLXTextGenerateQwen21", prompt="instruction")
        render = {"path":"text/run_00042.txt", "text":"generated", "label":"Saved with this image · text/run_00042.txt"}
        choices = png_choices(graph, [other, render])
        self.assertEqual(choices[0], {"label":"Positive · " + render["label"], "text":"generated"})
        self.assertFalse(any(c["label"].startswith("Positive") for c in png_choices(graph)))

    def test_positive_combined_branches_and_distinct_output_ports(self):
        graph = {
            "n": node("CLIPTextEncode", text="negative"),
            "b": node("CLIPTextEncode", text="second positive"),
            "a": node("CLIPTextEncode", text="first positive"),
            "c": node("ConditioningCombine", conditioning_1=["a", 0], conditioning_2=["b", 0]),
            "d": node("ControlNetApplyAdvanced", positive=["c", 0], negative=["n", 0]),
            "s": node("KSampler", positive=["d", 0], negative=["d", 1]),
            "other": node("KSampler", positive=["n", 0]),
            "img1": node("SaveImage", images=["s", 0], filename_prefix="run/image"),
            "img2": node("SaveImage", images=["other", 0], filename_prefix="other/image"),
        }
        choices = png_choices(graph, path="run/image_00001_.png")
        self.assertEqual({c["text"] for c in choices[:2]}, {"first positive", "second positive"})
        self.assertTrue(all(c["label"].startswith("Positive") for c in choices[:2]))
        self.assertEqual(choices[2]["text"], "negative")

    def test_workflow_only_positive_uses_link_and_selected_slot(self):
        graph = {"nodes":[
            {"id":1, "type":"CLIPTextEncode", "widgets_values":["negative"]},
            {"id":2, "type":"SDMLX_LoadPrompt", "widgets_values":["2", "unused", "scene"]},
            {"id":3, "type":"CLIPTextEncode", "widgets_values":["stale"],
             "inputs":[{"name":"text", "link":11}]},
            {"id":4, "type":"KSampler", "inputs":[{"name":"negative","link":12},
                                                    {"name":"positive","link":13}]},
        ], "links":[[11,2,0,3,0,"STRING"],[12,1,0,4,0,"CONDITIONING"],[13,3,0,4,1,"CONDITIONING"]]}
        choices = png_choices(graph, workflow=True)
        self.assertEqual([c["text"] for c in choices], ["scene", "negative"])
        self.assertTrue(choices[0]["label"].startswith("Positive"))

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.library = self.root / "prompts"

    def test_listing_and_lossless_read(self):
        self.assertEqual(browse(self.root)["items"], [])
        self.library.mkdir()
        folder = self.library / "Scenes"
        folder.mkdir()
        text = "  one\r\ntwo\r\n三\nfour\nfive  "
        (folder / "take10.TXT").write_bytes(text.encode("utf-8-sig"))
        (folder / "take2.txt").touch()
        (folder / "ignore.bin").touch()
        self.assertEqual(browse(self.root)["items"], [{"name":"Scenes", "directory":True}])
        items = browse(self.root, "Scenes")["items"]
        self.assertEqual([x["name"] for x in items], ["take2.txt", "take10.TXT"])
        self.assertEqual(items[1]["preview"], "  one\ntwo\n三\nfour")
        self.assertEqual(load(self.root, "Scenes/take10.TXT")["text"], text)

    def test_preview_byte_boundary_and_invalid_utf8(self):
        self.library.mkdir()
        (self.library / "a.txt").write_text("x" * (PREVIEW_BYTES-1) + "子")
        (self.library / "b.txt").write_bytes(b"\xff")
        a, b = browse(self.root)["items"]
        self.assertIn("preview", a)
        self.assertIn("error", b)
        with self.assertRaises(UnicodeError):
            load(self.root, "b.txt")

    def test_scope_and_paging(self):
        self.library.mkdir()
        (self.root / "outside.txt").write_text("outside")
        (self.library / "file.txt").symlink_to(self.root / "outside.txt")
        (self.library / "folder").symlink_to(self.root)
        for i in range(PAGE_SIZE + 1):
            (self.library / f"{i}.txt").touch()
        page = browse(self.root)
        self.assertEqual(page["next"], PAGE_SIZE)
        tail = browse(self.root, offset=page["next"])
        self.assertEqual([x["name"] for x in tail["items"]], [f"{PAGE_SIZE}.txt"])
        self.assertIsNone(tail["next"])
        for path in ["../outside.txt", "/outside.txt", "folder/outside.txt", "file.txt"]:
            with self.assertRaises((ValueError, OSError)):
                load(self.root, path)

    def test_workflow_image_and_output_scope(self):
        graph = {"nodes": [
            {"id":1, "type":"SDMLX_LoadPrompt", "widgets_values":["2","inactive","  selected 子  "]},
            {"id":2, "type":"CLIPTextEncode", "widgets_values":["stale"], "inputs":[{"name":"text","link":1}]},
            {"id":3, "type":"KSampler", "inputs":[{"name":"negative","link":2}]},
        ], "links":[[1,1,0,2,1,"STRING"], [2,2,0,3,2,"CONDITIONING"]]}
        exif = Image.Exif()
        exif[0x010f] = "workflow:" + json.dumps(graph)
        im = Image.new("RGB", (4, 4))
        for name in ("output.webp", "output.jpg"):
            im.save(self.root / name, exif=exif)
            choices = load(self.root, name, library="output")["choices"]
            self.assertEqual([c["text"] for c in choices], ["  selected 子  "])
            self.assertIn("negative", choices[0]["label"])
        (self.root / "log.json").write_text("{}")
        self.assertEqual(len(browse(self.root, library="output")["items"]), 2)
        with self.assertRaises(ValueError):
            load(self.root, "log.json", library="output")

    def test_nested_text_files_in_each_library(self):
        from unittest.mock import patch
        for library in ("prompts", "input", "output"):
            with self.subTest(library=library):
                directory = self.root / ("output" if library == "output" else "input")
                root = directory / "prompts" if library == "prompts" else directory
                folder = root / "text" / "runs"
                folder.mkdir(parents=True)
                path = folder / "take.TXT"
                text = f"{library}\r\ntwo\r\n三\nfour\nfive "
                path.write_bytes(text.encode("utf-8-sig"))
                page = gallery(directory, library, "text", "TAKE", 0, 48)
                self.assertEqual(page["total"], 1)
                item, = page["images"]
                self.assertEqual(item["preview"], f"{library}\ntwo\n三\nfour")
                self.assertEqual(item["path"], "text/runs/take.TXT")
                self.assertEqual(load(directory, item["path"], library=library), {"text":text})
                with patch("sdmlx_prompt_browser_fixture.prompt_browser._move_to_trash") as move:
                    trash_text(directory, item["path"], library=library)
                    move.assert_called_once_with(path.resolve())

    def test_api_prompt_precedes_workflow_and_missing_metadata(self):
        self.library.mkdir()
        info = PngImagePlugin.PngInfo()
        info.add_text("prompt", json.dumps({"2":{"class_type":"CLIPTextEncode","inputs":{"text":"executed"}}}))
        info.add_text("workflow", json.dumps({"nodes":[{"type":"CLIPTextEncode","widgets_values":["template"]}]}))
        im = Image.new("RGB", (4, 4))
        im.save(self.library/"generated.png", pnginfo=info)
        im.save(self.library/"plain.png")
        self.assertEqual(load(self.root, "generated.png")["choices"][0]["text"], "executed")
        self.assertEqual(load(self.root, "plain.png")["choices"], [])
        self.assertTrue(all(item["image"] for item in browse(self.root)["items"]))

    def test_output_choices_follow_job_and_file_version(self):
        from unittest.mock import patch
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker
        from app.database import db
        from app.assets.database import models

        engine = create_engine("sqlite://")
        self.addCleanup(engine.dispose)
        models.Asset.metadata.create_all(engine)
        sessions = sessionmaker(engine)
        def register(session, path, job, missing=False):
            stamp = path.stat()
            if hasattr(models, "AssetContent"):
                content = models.AssetContent(path=str(path), size_bytes=stamp.st_size,
                                              mtime_ns=stamp.st_mtime_ns, is_missing=missing)
                session.add(models.Asset(content=content, name=path.name, job_id=job))
            else:
                content = models.Asset(size_bytes=stamp.st_size)
                session.add(models.AssetReference(asset=content, file_path=str(path),
                            mtime_ns=stamp.st_mtime_ns, name=path.name, job_id=job, is_missing=missing))

        output = self.root / "output"
        output.mkdir()
        dataset = [("image_11.png", "text_59.txt", "first result"),
                   ("image_58.png", "text_79.txt", "second result")]
        info = PngImagePlugin.PngInfo()
        info.add_text("prompt", json.dumps({"1":{"class_type":"CLIPTextEncode","inputs":{"text":"shared template"}}}))
        with sessions.begin() as session:
            for image, filename, text in dataset:
                Image.new("RGB", (4, 4)).save(output / image, pnginfo=info)
                (output / filename).write_text(text)
                register(session, output / image, image)
                register(session, output / filename, image)
            outside = self.root / "not-in-output.txt"
            outside.write_text("private")
            register(session, outside, dataset[0][0])
        with patch.object(db, "Session", sessions):
            graph = {
                "gen": node("SDMLXTextGenerateQwen21", prompt="instruction"),
                "save": node("SaveText", text=["gen", 0], format="txt", filename_prefix="caption"),
                "pos": node("CLIPTextEncode", text=["save", 0]),
                "sampler": node("KSampler", positive=["pos", 0]),
                "img": node("SaveImage", filename_prefix="render", images=["sampler", 0]),
            }
            old = output / "render_00010_.png"
            renamed = output / "gallery.png"
            text_path = output / "caption_00027.txt"
            metadata = PngImagePlugin.PngInfo()
            metadata.add_text("prompt", json.dumps(graph))
            Image.new("RGB", (4, 4)).save(old, pnginfo=metadata)
            text_path.write_text("actual render prompt")
            with sessions.begin() as session:
                register(session, old, "render job", missing=True)
                register(session, text_path, "render job")
            old.rename(renamed)
            def first():
                return load(output, renamed.name, library="output")["choices"][0]
            self.assertEqual(first()["text"], "actual render prompt")
            self.assertTrue(first()["label"].startswith("Positive"))
            # Matching timestamps alone cannot attribute an unrelated SaveImage prefix.
            with renamed.open("rb") as stream:
                from sdmlx_prompt_browser_fixture.prompt_image import matches_embedded_output
                self.assertFalse(matches_embedded_output(stream, "other_00010_.png"))
            # A second historical job with the same size and timestamp is ambiguous.
            import os
            old2 = output / "render_00011_.png"
            os.link(renamed, old2)
            with sessions.begin() as session:
                register(session, old2, "different job", missing=True)
            old2.unlink()
            self.assertEqual(first()["text"], "instruction")
            for image, _, text in dataset:
                choices = load(output, image, library="output")["choices"]
                self.assertEqual([c["text"] for c in choices], [text, "shared template"])
            (output / dataset[0][1]).write_text("replaced text asset")
            with (output / dataset[1][0]).open("ab") as stream:
                stream.write(b"changed image")
            for image, _, _ in dataset:
                choices = load(output, image, library="output")["choices"]
                self.assertEqual([c["text"] for c in choices], ["shared template"])

    def test_configured_symlink_roots_and_nested_image_folders(self):
        for library in ("input", "output"):
            target = self.root / "volume" / library
            nested = target / "Scenes" / "Take 2"
            nested.mkdir(parents=True)
            configured = self.root / library
            configured.symlink_to(target, target_is_directory=True)
            (target / "external").symlink_to(self.root, target_is_directory=True)
            info = PngImagePlugin.PngInfo()
            info.add_text("prompt", json.dumps({"2":{"class_type":"CLIPTextEncode","inputs":{"text":library}}}))
            Image.new("RGB", (3, 3)).save(nested / "frame.png", pnginfo=info)
            self.assertEqual(browse(configured, library=library)["items"], [{"name":"Scenes","directory":True}])
            item, = browse(configured, "Scenes/Take 2", library=library)["items"]
            self.assertTrue(item["image"])
            self.assertEqual(load(configured, "Scenes/Take 2/frame.png", library=library)["choices"][0]["text"], library)
            with self.assertRaises((ValueError, OSError)):
                browse(configured, "external", library=library)

    def test_gallery_search_pages_and_thumbnail_paths(self):
        nested = self.library / "Series"
        nested.mkdir(parents=True)
        for name in ["note10.txt", "note2.txt", "skip.txt"]:
            (nested / name).write_text(name + "\nsecond line")
        (self.library / "external").symlink_to(self.root)
        page = gallery(self.root, "prompts", "", "NOTE", 0, 1)
        self.assertEqual(page["directories"], ["Series"])
        self.assertEqual(page["total"], 2)
        self.assertEqual(page["images"], [{"filename": "note2.txt", "path": "Series/note2.txt",
                                           "subfolder": "prompts/Series", "type": "input",
                                           "preview": "note2.txt\nsecond line"}])
        tail = gallery(self.root, "prompts", "", "note", 1, 1)
        self.assertEqual(tail["images"][0]["filename"], "note10.txt")
        self.assertEqual(gallery(self.root, "prompts", "", "", 0, 48)["total"], 0)

    def test_text_trash_targets_only_regular_library_text(self):
        from unittest.mock import patch
        self.library.mkdir()
        outside = self.root / "outside.txt"
        outside.touch()
        (self.library / "link.txt").symlink_to(outside)
        (self.library / "other.png").touch()
        valid = self.library / "example.txt"
        valid.touch()
        with patch("sdmlx_prompt_browser_fixture.prompt_browser._move_to_trash") as move:
            for path in ["link.txt", "../outside.txt", "other.png", "/outside.txt"]:
                with self.assertRaises((ValueError, OSError)):
                    trash_text(self.root, path)
            move.assert_not_called()
            trash_text(self.root, valid.name)
            move.assert_called_once_with(valid.resolve())
