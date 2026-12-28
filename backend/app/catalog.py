"""Parameterized catalog queries and scoped bookmark/profile reads."""


def like(value):
    return "%" + value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"


def paper_ids(conn, user_id):
    return [row[0] for row in conn.execute(
        "SELECT paper_id FROM bookmarks WHERE researcher_id=? ORDER BY paper_id", (user_id,))]


def user_tags(conn, user_id):
    return [dict(row) for row in conn.execute("""
        SELECT t.tag_id, t.tag, COUNT(*) AS count FROM bookmarks b
        JOIN paper_tags pt ON pt.paper_id=b.paper_id JOIN tags t ON t.tag_id=pt.tag_id
        WHERE b.researcher_id=? GROUP BY t.tag_id ORDER BY count DESC, t.tag_id LIMIT 10
        """, (user_id,))]


def papers_for_ids(conn, ids, user_id):
    if not ids:
        return []
    placeholders = ",".join("?" for _ in ids)
    rows = conn.execute(f"""
        SELECT p.*, EXISTS(SELECT 1 FROM bookmarks b WHERE b.paper_id=p.paper_id
        AND b.researcher_id=?) AS saved FROM papers p WHERE p.paper_id IN ({placeholders})
        """, [user_id, *ids])
    papers = {row["paper_id"]: dict(row, saved=bool(row["saved"]), tags=[]) for row in rows}
    for row in conn.execute(f"""
        SELECT pt.paper_id,t.tag_id,t.tag FROM paper_tags pt JOIN tags t USING(tag_id)
        WHERE pt.paper_id IN ({placeholders}) ORDER BY pt.paper_id,t.tag,t.tag_id
        """, ids):
        papers[row["paper_id"]]["tags"].append({"tag_id": row["tag_id"], "tag": row["tag"]})
    return [papers[paper_id] for paper_id in ids if paper_id in papers]


def search(conn, user_id, q, field, tag_id, limit, offset, saved_only=False):
    if field not in {"all", "title", "abstract", "tag"}:
        raise ValueError("Unknown search field")
    conditions, params = [], []
    if q:
        fields = [field] if field != "all" else ["title", "abstract", "tag"]
        matches = []
        for name in fields:
            if name == "tag":
                matches.append("""EXISTS (SELECT 1 FROM paper_tags pt JOIN tags t USING(tag_id)
                    WHERE pt.paper_id=p.paper_id AND t.tag LIKE ? ESCAPE '\\')""")
            else:
                matches.append(f"p.{name} LIKE ? ESCAPE '\\'")
            params.append(like(q))
        conditions.append("(" + " OR ".join(matches) + ")")
    if tag_id is not None:
        conditions.append("EXISTS (SELECT 1 FROM paper_tags pt WHERE pt.paper_id=p.paper_id AND pt.tag_id=?)")
        params.append(tag_id)
    if saved_only:
        conditions.append("EXISTS (SELECT 1 FROM bookmarks b WHERE b.paper_id=p.paper_id AND b.researcher_id=?)")
        params.append(user_id)
    where = " WHERE " + " AND ".join(conditions) if conditions else ""
    total = conn.execute("SELECT COUNT(*) FROM papers p" + where, params).fetchone()[0]
    ids = [row[0] for row in conn.execute("SELECT p.paper_id FROM papers p" + where +
                                         " ORDER BY p.paper_id LIMIT ? OFFSET ?", [*params, limit, offset])]
    return {"items": papers_for_ids(conn, ids, user_id), "total": total, "limit": limit, "offset": offset}
