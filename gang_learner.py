# -*- coding: utf-8 -*-
"""
找物品外观自学习（从用户手动点击的录屏会话里提取正样本，追加进 find_bank 副表）

规则与 D:\\MHXY_RECORDER\\coop_learner.learn_find_from_sessions 一致：
  - F：用户点击前最近一帧（间隔 0.03~3.0s），点击格未被绿勾盖住；
  - G：点击后 0.15~6s 内首帧计数恰好 +1（且期间无第二次点击），同位置出现绿勾；
        或点在最后一件（c0 == n0-1）后弹窗关闭、期间无第二次点击（fallback_close）；
  - 其余格至少 60% 未滚动变化（防滚屏错配）；
  - 当前库对该格最高分仍低于阈值（没学牢）才收进 custom_items.json + custom_icons/auto_*.png。
只写副表 custom_items.json / custom_icons/，不动官方 items.json / features.npz；
批量入库后热重置 finditem._BANK。
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime

import cv2
import numpy as np

import finditem
import puzzle

ROOT = os.path.dirname(os.path.abspath(__file__))
BANK_DIR = os.path.join(ROOT, "find_bank")
CUSTOM_JSON = os.path.join(BANK_DIR, "custom_items.json")
CUSTOM_ICON_DIR = os.path.join(BANK_DIR, "custom_icons")
WATERMARK_PATH = os.path.join(BANK_DIR, "learn_watermarks.json")

# 新模板入库的「库内现有最高分上限」：已经达到高置信认识的就不重复加
SCORE_CEILING_DEFAULT = 0.74
SCORE_CEILING_MAP = {"精魄灵石": 0.86, "复活药": 0.78}

_LOG_FN = None


def set_logger(fn):
    global _LOG_FN
    _LOG_FN = fn


def _log(msg: str) -> None:
    if _LOG_FN is not None:
        try:
            _LOG_FN(msg)
        except Exception:
            pass


def _atomic_write_json(path: str, data) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _imwrite(path: str, img) -> bool:
    ok, buf = cv2.imencode(os.path.splitext(path)[1] or ".png", img)
    if not ok:
        return False
    with open(path, "wb") as f:
        f.write(buf.tobytes())
    return True


def _feat_sim(f1: np.ndarray, f2: np.ndarray) -> float:
    a, b = f1[:26], f1[26:]
    c, d = f2[:26], f2[26:]
    ia = 1.0 - 0.5 * float(np.abs(c - a).sum())
    ib = 1.0 - 0.5 * float(np.abs(d - b).sum())
    return 0.8 * ia + 0.2 * ib


def _load_events(sess_dir: str) -> list:
    p = os.path.join(sess_dir, "events.jsonl")
    out = []
    if not os.path.exists(p):
        return out
    try:
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    e = json.loads(line)
                except Exception:
                    continue
                if e.get("type") == "mouse_down" and e.get("button", "left") == "left":
                    if "t" in e and "x" in e and "y" in e:
                        if e.get("hit") is False:
                            continue
                        out.append(e)
    except Exception:
        return []
    out.sort(key=lambda e: e["t"])
    return out


def _frame_count(img, fm: dict, cache: dict, idx: int):
    c = fm.get("count")
    if isinstance(c, str) and "/" in c:
        return finditem.parse_count(c)
    if idx not in cache:
        cache[idx] = finditem.read_target_fast(img)
    return finditem.parse_count(cache[idx].get("count", ""))


def _frame_cat(img, fm: dict, cache: dict, idx: int) -> str:
    cat = fm.get("category")
    if cat and finditem.resolve_category(cat) in finditem.load_bank()["cat_idx"]:
        return finditem.resolve_category(cat)
    if idx not in cache:
        cache[idx] = finditem.read_target_fast(img)
    rc = finditem.resolve_category(cache[idx].get("category", ""))
    return rc if rc in finditem.load_bank()["cat_idx"] else ""


def _lime_px(tile) -> int:
    hsv = cv2.cvtColor(tile, cv2.COLOR_BGR2HSV)
    return int((cv2.inRange(hsv, (47, 140, 160), (62, 255, 255)) > 0).sum())


def _tile_mad(a, b) -> float:
    h = min(a.shape[0], b.shape[0])
    w = min(a.shape[1], b.shape[1])
    return float(np.abs(a[:h, :w].astype(np.float32) - b[:h, :w].astype(np.float32)).mean())


def _cell_near(cells: list, cx: int, cy: int, max_d: float = 12.0):
    best, bd = None, max_d
    for c in cells:
        ccx, ccy = c["center"]
        d = ((ccx - cx) ** 2 + (ccy - cy) ** 2) ** 0.5
        if d < bd:
            best, bd = c, d
    return best


def _next_custom_seq() -> int:
    seq = 0
    if os.path.isdir(CUSTOM_ICON_DIR):
        for fn in os.listdir(CUSTOM_ICON_DIR):
            if fn.startswith("auto_") and fn.endswith(".png"):
                try:
                    seq = max(seq, int(fn[5:-4].split("_")[0]) + 1)
                except ValueError:
                    pass
    return seq


def learn_find_from_sessions(sess_dirs, max_new: int = 8, time_budget: float = 3.0,
                             watermarks: dict | None = None, dry_run: bool = False) -> dict:
    """从若干会话的用户点击里提取干净正样本扩充 custom_items.json。"""
    t_start = time.time()
    watermarks = watermarks if watermarks is not None else {}
    report = {"added": [], "scanned_clicks": 0, "matched": 0, "candidates": []}
    if not sess_dirs:
        return report

    os.makedirs(CUSTOM_ICON_DIR, exist_ok=True)
    if os.path.exists(CUSTOM_JSON):
        cdata = json.load(open(CUSTOM_JSON, encoding="utf-8"))
    else:
        cdata = {"items": []}
    citems = cdata.setdefault("items", [])
    existing_names = {it.get("name") for it in citems}
    next_seq = _next_custom_seq()
    added_feats: list[tuple[str, np.ndarray]] = []
    bank = finditem.load_bank()

    for sess_dir in sess_dirs:
        if time.time() - t_start > time_budget or len(report["added"]) >= max_new:
            break
        meta_p = os.path.join(sess_dir, "meta.json")
        if not os.path.exists(meta_p):
            continue
        try:
            meta = json.load(open(meta_p, encoding="utf-8"))
        except Exception:
            continue
        frames = sorted(meta.get("frames", []), key=lambda x: x.get("t", 0))
        if len(frames) < 2 or any("t" not in fm for fm in frames):
            continue   # 旧会话没有浮点 t，跳过
        events = _load_events(sess_dir)
        if not events:
            continue
        sess_name = os.path.basename(os.path.normpath(sess_dir))
        wm = watermarks.get(sess_name, -1.0)
        max_frame_t = max(fm.get("t", 0) for fm in frames)
        runs, cur_run, prev_t = [], [], None
        for i, fm in enumerate(frames):
            if fm.get("kind") and fm["kind"] not in ("find",):
                # 关闭帧（closed）也放进 run 尾部，作为 fallback_close 的关闭时间戳
                if cur_run:
                    cur_run.append(i)
                continue
            t = fm.get("t", 0)
            if prev_t is None or t - prev_t <= 3.5:
                cur_run.append(i)
            else:
                runs.append(cur_run)
                cur_run = [i]
            prev_t = t
        if cur_run:
            runs.append(cur_run)
        if not runs:
            continue

        img_cache: dict = {}

        def get_img(idx):
            if idx not in img_cache:
                p = os.path.join(sess_dir, frames[idx]["file"])
                im = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR) if os.path.exists(p) else None
                img_cache[idx] = im
                if len(img_cache) > 12:
                    oldest = next(iter(img_cache))
                    if oldest != idx:
                        img_cache.pop(oldest, None)
            return img_cache[idx]

        ocr_cache: dict = {}
        evs = [e for e in events if e["t"] > wm and e["t"] <= max_frame_t - 0.2]
        ev_times = [e["t"] for e in events]
        max_handled_t = wm

        for e in evs:
            if time.time() - t_start > time_budget or len(report["added"]) >= max_new:
                break
            report["scanned_clicks"] += 1
            et, ex, ey = float(e["t"]), int(e["x"]), int(e["y"])
            handled = False
            for run in runs:
                # run 的时间范围（关闭帧也算在尾部）
                t0, t1 = frames[run[0]]["t"], frames[run[-1]]["t"]
                if et < t0 or et > t1:
                    continue
                f_idx = None
                for i in run:
                    fm = frames[i]
                    if fm.get("kind") != "find":
                        continue
                    if fm["t"] <= et - 0.03:
                        f_idx = i
                if f_idx is None or et - frames[f_idx]["t"] > 3.0:
                    handled = True
                    break
                imF = get_img(f_idx)
                if imF is None:
                    handled = True
                    break
                cat = _frame_cat(imF, frames[f_idx], ocr_cache, f_idx)
                c0, n0 = _frame_count(imF, frames[f_idx], ocr_cache, f_idx)
                if not cat or c0 is None or c0 >= n0:
                    handled = True
                    break

                g_idx = None
                c1 = None
                for i in run:
                    fm = frames[i]
                    if fm.get("kind") != "find":
                        continue
                    tg = fm["t"]
                    if tg < et + 0.15:
                        continue
                    if tg > et + 6.0:
                        break
                    imG_try = get_img(i)
                    if imG_try is None:
                        continue
                    cg, ng = _frame_count(imG_try, fm, ocr_cache, i)
                    if ng == n0 and cg == c0 + 1:
                        g_idx, c1 = i, cg
                        break
                    if cg is not None and cg > c0 + 1:
                        break
                fb_mode = False
                f_cells = None
                if g_idx is None:
                    fb_close_t = None
                    if c0 == n0 - 1:
                        # 最后一件点掉后可能先弹结算/红按钮，脚本过几秒才判到面板消失；
                        # 关闭窗口放宽到 30s，仍要求期间无第二次点击（归属唯一）。
                        close_window = 30.0
                        for i in range(f_idx + 1, len(frames)):
                            tg = frames[i].get("t", 0)
                            if tg <= et:
                                continue
                            if tg > et + close_window:
                                break
                            if frames[i].get("kind") == "find":
                                im_try = get_img(i)
                                if im_try is None:
                                    continue
                                cg, ng = _frame_count(im_try, frames[i], ocr_cache, i)
                                if cg is not None and ng == n0 and cg >= c0 + 1:
                                    break
                                continue
                            fb_close_t = tg
                            break
                    if fb_close_t is None:
                        handled = True
                        break
                    n_after = sum(1 for tt in ev_times if et < tt <= fb_close_t)
                    if n_after != 0:
                        handled = True
                        break
                    f_cells = finditem.grid_cells(imF)
                    f_cell = finditem.cell_at(imF, ex, ey)
                    if f_cell is None:
                        f_cell = _cell_near(f_cells, ex, ey, max_d=32.0)
                    if f_cell is None or finditem.already_marked(f_cell["tile"]):
                        handled = True
                        break
                    f_tile = f_cell["tile"]
                    fb_mode = True
                else:
                    n_after = sum(1 for tt in ev_times if et < tt <= frames[g_idx]["t"])
                    if n_after != 0:
                        handled = True
                        break
                    imG = get_img(g_idx)
                    if imG is None:
                        handled = True
                        break
                    f_cells = finditem.grid_cells(imF)
                    f_cell = finditem.cell_at(imF, ex, ey)
                    if f_cell is None:
                        f_cell = _cell_near(f_cells, ex, ey, max_d=32.0)
                    if f_cell is None:
                        handled = True
                        break
                    g_cells = finditem.grid_cells(imG)
                    g_cell = _cell_near(g_cells, f_cell["center"][0], f_cell["center"][1], max_d=12.0)
                    if g_cell is None:
                        handled = True
                        break
                    if finditem.already_marked(f_cell["tile"]):
                        handled = True
                        break
                    f_tile, g_tile = f_cell["tile"], g_cell["tile"]
                    marked_gain = _lime_px(g_tile) - _lime_px(f_tile)
                    if not finditem.already_marked(g_tile) and marked_gain < 50:
                        handled = True
                        break
                    same, tot = 0, 0
                    for fc in f_cells:
                        if fc["center"] == f_cell["center"]:
                            continue
                        gc = _cell_near(g_cells, fc["center"][0], fc["center"][1], max_d=10.0)
                        if gc is not None:
                            tot += 1
                            if _tile_mad(fc["tile"], gc["tile"]) < 28.0:
                                same += 1
                    if tot < 5 or same / max(tot, 1) < 0.60:
                        handled = True
                        break

                report["matched"] += 1
                feat = finditem.tile_feat(f_tile)
                idxs = bank["cat_idx"].get(cat, [])
                cur_best = float(max(finditem._cell_scores(feat, bank)[k] for k in idxs)) if idxs else 0.0
                ceiling = SCORE_CEILING_MAP.get(cat, SCORE_CEILING_DEFAULT)
                info = {"cat": cat, "cur_best": round(cur_best, 4), "ceiling": ceiling,
                        "src": f"{sess_name}/f{frames[f_idx]['index']:06d}@{et:.3f}",
                        "click": (ex, ey), "fallback_close": bool(fb_mode)}
                if cur_best >= ceiling:
                    info["skip"] = "库内已高分认识"
                    report["candidates"].append(info)
                    handled = True
                    break
                dup = False
                for ccat, cfeat in added_feats:
                    if ccat == cat and _feat_sim(feat, cfeat) > 0.93:
                        dup = True
                        break
                if dup:
                    info["skip"] = "与本批已采纳模板重复"
                    report["candidates"].append(info)
                    handled = True
                    break
                if dry_run:
                    icon_path = None
                else:
                    fn = f"auto_{next_seq:04d}.png"
                    next_seq += 1
                    icon_path = os.path.join(CUSTOM_ICON_DIR, fn)
                    if not _imwrite(icon_path, f_tile):
                        handled = True
                        break
                    nm_base = str(frames[f_idx].get("target") or "").strip() or cat
                    nm = f"{nm_base}(自学习·{fn[:-4]})"
                    while nm in existing_names:
                        nm = nm + "_x"
                    existing_names.add(nm)
                    rec = {"name": nm, "file": f"custom_icons/{fn}",
                           "feat_kind": "tile", "categories": [cat],
                           "source": "user_click_close_verified" if fb_mode else "user_click_verified",
                           "src": info["src"], "score_before": round(cur_best, 3)}
                    citems.append(rec)
                    _atomic_write_json(CUSTOM_JSON, cdata)
                    report["added"].append(rec)
                    bank["names"].append(nm)
                    bank["feats"] = np.vstack([bank["feats"], feat[None, :]])
                    bank["categories"].setdefault(cat, []).append(nm)
                    name_idx = {n: i for i, n in enumerate(bank["names"])}
                    bank["cat_idx"][cat] = [name_idx[n] for n in bank["categories"][cat] if n in name_idx]
                if dry_run:
                    report["added"].append({"cat": cat, "cur_best": round(cur_best, 4),
                                           "src": info["src"], "tile": f_tile})
                added_feats.append((cat, feat))
                info["accepted"] = True
                report["candidates"].append(info)
                handled = True
                break

            if time.time() - t_start <= time_budget and len(report["added"]) < max_new:
                max_handled_t = max(max_handled_t, et)
        watermarks[sess_name] = max_handled_t

    if not dry_run and report["added"]:
        finditem._BANK = None
        finditem.load_bank()
    return report


def _load_watermarks() -> dict:
    if not os.path.exists(WATERMARK_PATH):
        return {}
    try:
        data = json.load(open(WATERMARK_PATH, encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def learn_session(sess_dir: str, max_new: int = 8, time_budget: float = 3.0) -> dict:
    """学习单个找物品会话（用持久化水位线去重），入库后热重载图标库。"""
    if not sess_dir or not os.path.isdir(sess_dir):
        return {"added": [], "scanned_clicks": 0, "matched": 0, "candidates": []}
    wm = _load_watermarks()
    rep = learn_find_from_sessions([sess_dir], max_new=max_new, time_budget=time_budget, watermarks=wm)
    try:
        _atomic_write_json(WATERMARK_PATH, wm)
    except Exception:
        pass
    if rep["added"]:
        _log(f"找东西自学习：新入库 {len(rep['added'])} 个模板 -> "
             + ", ".join(it.get("name", "?") for it in rep["added"]))
    elif rep["candidates"]:
        skips = [c.get("skip") for c in rep["candidates"] if c.get("skip")]
        if skips:
            _log(f"找东西自学习：核对 {len(rep['candidates'])} 个点击，跳过（{skips[0]}）")
    return rep


# ----------------------------------------------------------------------------
# 拼图库外新图样：用户手动通关后入待审队列，两次独立通关位置逐一吻合才自动入库
# ----------------------------------------------------------------------------
PUZZLE_QUEUE_DIR = os.path.join(ROOT, "learn_queue", "puzzle")


def _load_pending_candidates() -> list:
    out = []
    if not os.path.isdir(PUZZLE_QUEUE_DIR):
        return out
    for name in sorted(os.listdir(PUZZLE_QUEUE_DIR)):
        d = os.path.join(PUZZLE_QUEUE_DIR, name)
        mp = os.path.join(d, "meta.json")
        if not os.path.isdir(d) or not os.path.exists(mp):
            continue
        try:
            m = json.load(open(mp, encoding="utf-8"))
        except Exception:
            continue
        if m.get("status") != "pending":
            continue
        tiles, ok = [], True
        for i in range(4):
            p = os.path.join(d, f"pos_{i}.png")
            im = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR) if os.path.exists(p) else None
            if im is None:
                ok = False
                break
            tiles.append(im)
        if ok:
            out.append({"dir": d, "id": name, "meta": m, "tiles": tiles})
    return out


def record_puzzle_candidate(tiles: list, source: str = "manual_close") -> dict:
    """库外拼图用户手动通关后收尾候选入队；与另一次独立通关逐位置吻合则自动入库。"""
    if tiles is None or len(tiles) != 4 or any(t is None for t in tiles):
        return {"status": "invalid_tiles"}
    mb = puzzle.match_bank(tiles)
    if mb:
        return {"status": "already_in_bank", "name": mb["name"]}

    os.makedirs(PUZZLE_QUEUE_DIR, exist_ok=True)
    pending = _load_pending_candidates()
    for item in pending:
        nccs = [puzzle._ncc(tiles[i], item["tiles"][i]) for i in range(4)]
        if min(nccs) >= 0.80 and float(np.mean(nccs)) >= 0.85:
            name = f"learned_{datetime.now().strftime('%m%d_%H%M%S')}"
            ok = puzzle.register_bank(name, item["tiles"], {0: 0, 1: 1, 2: 2, 3: 3})
            if not ok:
                return {"status": "register_failed"}
            mp = os.path.join(item["dir"], "meta.json")
            try:
                m = json.load(open(mp, encoding="utf-8"))
                m["status"] = "promoted"
                m["promoted_bank_name"] = name
                m["promote_mode"] = "two_solve_consensus"
                _atomic_write_json(mp, m)
            except Exception:
                pass
            # 当前这次也留一份 promoted 记录便于溯源
            cid = "cand_" + datetime.now().strftime("%m%d_%H%M%S_%f")[:-4]
            nd = os.path.join(PUZZLE_QUEUE_DIR, cid)
            os.makedirs(nd, exist_ok=True)
            for i in range(4):
                _imwrite(os.path.join(nd, f"pos_{i}.png"), tiles[i])
            _atomic_write_json(os.path.join(nd, "meta.json"), {
                "status": "promoted", "promoted_bank_name": name,
                "promote_mode": "two_solve_consensus", "matched_with": item["id"],
                "source": source, "nccs": [round(x, 3) for x in nccs]})
            return {"status": "promoted", "name": name,
                    "nccs": [round(x, 3) for x in nccs], "matched_with": item["id"]}

    # 未达成共识 → 入待审队列（同一候选不重复入）
    for item in pending:
        nccs = [puzzle._ncc(tiles[i], item["tiles"][i]) for i in range(4)]
        if min(nccs) >= 0.80 and float(np.mean(nccs)) >= 0.85:
            return {"status": "already_pending", "id": item["id"]}
    cid = "cand_" + datetime.now().strftime("%m%d_%H%M%S_%f")[:-4]
    nd = os.path.join(PUZZLE_QUEUE_DIR, cid)
    os.makedirs(nd, exist_ok=True)
    for i in range(4):
        _imwrite(os.path.join(nd, f"pos_{i}.png"), tiles[i])
    _atomic_write_json(os.path.join(nd, "meta.json"), {
        "status": "pending", "source": source,
        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})
    return {"status": "queued", "id": cid}