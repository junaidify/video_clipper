"""
Media Serving Routes Blueprint
Static file server for uploads, generated clips, and video library.
"""
from flask import Blueprint, abort, send_from_directory

from video_clipper.web.context import (
    UPLOAD_FOLDER, OUTPUT_FOLDER, LIBRARY_FOLDER, get_job_state
)

media_bp = Blueprint("media_serving", __name__)


@media_bp.route("/uploads/<path:filename>")
def serve_upload(filename: str):
    return send_from_directory(UPLOAD_FOLDER, filename)


@media_bp.route("/clips_output/<path:filename>")
def serve_clip(filename: str):
    return send_from_directory(OUTPUT_FOLDER, filename)


@media_bp.route("/clips/<job_id>/<path:filename>")
def serve_job_clip(job_id: str, filename: str):
    state = get_job_state(job_id)
    if state and state.get("output_dir"):
        return send_from_directory(state["output_dir"], filename)
    abort(404)


@media_bp.route("/video_library/<path:filename>")
def serve_library_file(filename: str):
    return send_from_directory(LIBRARY_FOLDER, filename)
