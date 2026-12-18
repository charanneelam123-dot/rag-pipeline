import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import pipeline


class PipelineTests(unittest.TestCase):
    def test_load_and_split_text(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "note.txt"
            path.write_text("red blue green yellow orange violet")
            parts = pipeline.chunk_documents(pipeline.load_documents(str(path)), 12, 2)
            self.assertGreater(len(parts), 1)
            self.assertTrue(all(len(p.page_content) <= 12 for p in parts))
            self.assertEqual(parts[0].metadata["source"], str(path))

    def test_reuse_existing_index(self):
        with patch("pipeline.os.path.exists", return_value=True), patch(
            "pipeline.load_vector_store"
        ) as load, patch("pipeline.load_documents") as ingest, patch(
            "pipeline.build_qa_chain"
        ) as chain, patch("pipeline.query_pipeline") as ask:
            pipeline.run_pipeline("unused.pdf", ["first", "second"])
            ingest.assert_not_called()
            chain.assert_called_once_with(load.return_value)
            self.assertEqual(
                [call.args[1] for call in ask.call_args_list], ["first", "second"]
            )

    def test_new_index(self):
        with patch("pipeline.os.path.exists", return_value=False), patch(
            "pipeline.load_documents", return_value=[]
        ) as ingest, patch("pipeline.create_vector_store") as store, patch(
            "pipeline.build_qa_chain"
        ) as chain:
            pipeline.run_pipeline("document.txt", [])
            ingest.assert_called_once_with("document.txt")
            store.assert_called_once_with([], "./chroma_db")
            chain.assert_called_once_with(store.return_value)
