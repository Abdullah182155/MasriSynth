"""Review UI — FastAPI server for human-in-the-loop review."""

import sys
import os
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.db import SSDPDatabase

# We'll use a simple HTTP server approach that works without FastAPI
from http.server import HTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
import mimetypes


class ReviewDatabase:
    """Thin wrapper around SSDPDatabase for the review UI."""

    def __init__(self, db_path="data/metadata/ssdp.db"):
        self.db = SSDPDatabase(db_path)

    def get_review_queue(self):
        samples = self.db.get_samples_for_review(limit=100)
        # Also get auto-accepted for browsing
        all_scored = self.db.get_samples_by_stage("quality_scored", limit=500)
        return all_scored

    def update_review(self, sample_id, status, tags=None):
        updates = {"review_status": status}
        if tags:
            updates["tags_json"] = tags
        self.db.update_sample(sample_id, updates)

    def get_stats(self):
        return self.db.get_stats()

    def get_all_samples(self):
        return self.db.get_all_samples()


# Global DB instance
review_db = None


class ReviewHandler(SimpleHTTPRequestHandler):
    """HTTP handler for the review UI."""

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/" or path == "/index.html":
            self._serve_html()
        elif path == "/api/samples":
            self._api_get_samples()
        elif path == "/api/stats":
            self._api_get_stats()
        elif path.startswith("/audio/"):
            self._serve_audio(path)
        else:
            self.send_error(404)

    def do_POST(self):
        parsed = urlparse(self.path)

        if parsed.path == "/api/review":
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length).decode("utf-8")
            data = json.loads(body)

            sample_id = data.get("id")
            status = data.get("status")
            tags = data.get("tags", [])

            if sample_id and status:
                review_db.update_review(sample_id, status, tags)
                self._json_response({"success": True})
            else:
                self._json_response({"success": False, "error": "Missing id or status"}, 400)
        else:
            self.send_error(404)

    def _api_get_samples(self):
        samples = review_db.get_all_samples()
        cleaned = []
        for s in samples:
            # Parse JSON fields for the frontend
            for key in ["quality_breakdown_json", "tags_json", "augmentations_json", "persona_json"]:
                val = s.get(key, "")
                if isinstance(val, str) and val:
                    try:
                        s[key] = json.loads(val)
                    except (json.JSONDecodeError, TypeError):
                        s[key] = {}
            cleaned.append(s)
        self._json_response(cleaned)

    def _api_get_stats(self):
        stats = review_db.get_stats()
        self._json_response(stats)

    def _serve_audio(self, path):
        """Serve audio files — resolves from multiple locations."""
        filename = path.split("/")[-1]

        # Get project root (where the server is run from)
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

        # Search locations (both relative and absolute)
        search_paths = [
            os.path.join(project_root, "data", "audio", "augmented", filename),
            os.path.join(project_root, "data", "audio", "raw", filename),
            os.path.join("data", "audio", "augmented", filename),
            os.path.join("data", "audio", "raw", filename),
        ]

        # Also try to find from DB path directly
        filepath = None
        for sp in search_paths:
            if os.path.exists(sp):
                filepath = sp
                break

        if not filepath:
            self.send_error(404, f"Audio not found: {filename}")
            return

        try:
            file_size = os.path.getsize(filepath)

            # Support Range requests (needed for HTML5 audio seeking)
            range_header = self.headers.get("Range")
            if range_header:
                # Parse "bytes=start-end"
                range_spec = range_header.replace("bytes=", "")
                parts = range_spec.split("-")
                start = int(parts[0]) if parts[0] else 0
                end = int(parts[1]) if len(parts) > 1 and parts[1] else file_size - 1
                length = end - start + 1

                self.send_response(206)  # Partial content
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
                self.send_header("Content-Length", length)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()

                with open(filepath, "rb") as f:
                    f.seek(start)
                    self.wfile.write(f.read(length))
            else:
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", file_size)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()

                with open(filepath, "rb") as f:
                    self.wfile.write(f.read())
        except Exception as e:
            self.send_error(500, f"Error serving audio: {e}")

    def _serve_html(self):
        html_path = os.path.join(os.path.dirname(__file__), "review_ui.html")
        if not os.path.exists(html_path):
            # Generate inline
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(b"<h1>Review UI HTML not found. Run from project root.</h1>")
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        with open(html_path, "r", encoding="utf-8") as f:
            self.wfile.write(f.read().encode("utf-8"))

    def _json_response(self, data, code=200):
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))

    def log_message(self, format, *args):
        """Log requests for debugging."""
        if "/audio/" in str(args):
            print(f"[AUDIO] {args[0]}", flush=True)


def main():
    global review_db

    parser = argparse.ArgumentParser(description="SSDP Review UI Server")
    parser.add_argument("-p", "--port", type=int, default=8080)
    parser.add_argument("-d", "--db", type=str, default="data/metadata/ssdp.db")
    args = parser.parse_args()

    review_db = ReviewDatabase(args.db)

    server = HTTPServer(("127.0.0.1", args.port), ReviewHandler)
    print(f"\n{'='*50}")
    print(f"  SSDP Review UI")
    print(f"  http://127.0.0.1:{args.port}")
    print(f"  Database: {args.db}")
    print(f"{'='*50}\n")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down review server...")
        server.shutdown()


if __name__ == "__main__":
    main()
