"""
Job status API.

Long-running work (streamed backtests, and anything submitted with
``jobs.submit``) returns a job id rather than holding a connection open.
These endpoints are how a client finds out what happened.
"""

import logging

from flask import Blueprint, jsonify, request

from core.webapp import jobs
from core.webapp.auth import require_auth

logger = logging.getLogger(__name__)

jobs_bp = Blueprint('jobs', __name__)


@jobs_bp.route('/jobs', methods=['GET'])
@require_auth
def list_jobs():
    """List recent jobs, newest first.

    Query params:
        kind: filter by job kind, e.g. ``walk_forward``
        limit: how many to return (default 50, max 200)
    """
    kind = request.args.get('kind')
    try:
        limit = min(int(request.args.get('limit', 50)), 200)
    except ValueError:
        return jsonify({"status": "error",
                        "message": "'limit' must be an integer"}), 400

    found = jobs.list_jobs(kind=kind, limit=limit)
    return jsonify({
        "status": "success",
        "data": {
            # Results can be large; the list view carries metadata only.
            "jobs": [j.as_dict(include_result=False) for j in found],
            "pool": jobs.pool_status(),
        },
    }), 200


@jobs_bp.route('/jobs/<job_id>', methods=['GET'])
@require_auth
def get_job(job_id):
    """Return one job, including its result once it has succeeded.

    Returns 202 while the job is still running so a polling client can
    branch on the status code alone.
    """
    job = jobs.get_job(job_id)
    if job is None:
        return jsonify({"status": "error", "message": "Unknown job id"}), 404

    return jsonify({"status": "success", "data": job.as_dict()}), (
        200 if job.is_done else 202
    )
