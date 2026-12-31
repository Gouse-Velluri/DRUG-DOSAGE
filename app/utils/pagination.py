from flask import request


def paginate(query, serializer, default_per_page=20, max_per_page=100):
    page = max(1, int(request.args.get("page", 1)))
    per_page = min(max_per_page, max(1, int(request.args.get("per_page", default_per_page))))
    pag = query.paginate(page=page, per_page=per_page, error_out=False)
    return {
        "items": [serializer(x) for x in pag.items],
        "page": pag.page,
        "per_page": pag.per_page,
        "total": pag.total,
        "pages": pag.pages,
    }
