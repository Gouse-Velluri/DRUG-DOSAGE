from flask import jsonify


def ok(data=None, message="OK", code=200):
    return jsonify({"success": True, "message": message, "data": data}), code


def err(message="Error", code=400, details=None):
    payload = {"success": False, "message": message}
    if details is not None:
        payload["details"] = details
    return jsonify(payload), code
