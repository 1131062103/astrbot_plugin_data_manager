from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.star import Context, Star
from astrbot.core.config.default import DB_PATH

PLUGIN_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = PLUGIN_DIR / "exports"


@dataclass(frozen=True)
class Persona:
    id: int
    name: str
    prompt: str


@dataclass(frozen=True)
class Round:
    conv_id: int
    inner_id: int
    start: int
    end: int
    user: str
    assistant: str


class DataManagerPlugin(Star):
    """Persona + conversation manager."""

    def __init__(self, context: Context, config: dict | None = None):
        super().__init__(context)
        self.config = config or {}
        self.db_path = Path(DB_PATH)
        self.output_dir = self._path(self.config.get("output_dir"), DEFAULT_OUTPUT_DIR)
        self.current_conv: dict[str, int] = {}
        self.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info("DataManager loaded, db=%s, output=%s", self.db_path, self.output_dir)

    @staticmethod
    def _path(raw: Any, default: Path) -> Path:
        raw = str(raw or "").strip()
        return Path(raw).expanduser() if raw else default

    def _db(self) -> sqlite3.Connection:
        if not self.db_path.exists():
            raise FileNotFoundError(f"AstrBot database not found: {self.db_path}")
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    @staticmethod
    def _key(event: AstrMessageEvent) -> str:
        return getattr(event, "unified_msg_origin", None) or "default"

    @staticmethod
    def _brief(text: str, limit: int = 80) -> str:
        text = " ".join((text or "").split())
        return text if len(text) <= limit else text[:limit] + "..."

    @staticmethod
    def _idx(value: Any) -> int | None:
        try:
            n = int(value)
            return n if n > 0 else None
        except Exception:
            return None

    # ---------- persona ----------
    def _personas(self) -> list[Persona]:
        with closing(self._db()) as db:
            rows = db.execute("SELECT id, persona_id, system_prompt FROM personas ORDER BY id").fetchall()
        return [Persona(r["id"], r["persona_id"], r["system_prompt"] or "") for r in rows]

    def _persona(self, index: Any) -> Persona | None:
        i, rows = self._idx(index), self._personas()
        return rows[i - 1] if i and i <= len(rows) else None

    def _set_persona(self, pid: int, prompt: str) -> None:
        with closing(self._db()) as db:
            db.execute("UPDATE personas SET system_prompt=?, updated_at=CURRENT_TIMESTAMP WHERE id=?", (prompt, pid))
            db.commit()

    @filter.command_group("pers")
    def pers(self):
        """人格管理：/pers list|show|edit"""
        pass

    @pers.command("list")
    async def pers_list(self, event: AstrMessageEvent):
        try:
            rows = self._personas()
            msg = "📋 人格列表\n" + "\n".join(f"{i}. {p.name} — {self._brief(p.prompt, 120)}" for i, p in enumerate(rows, 1)) if rows else "📭 当前没有人格设定。"
        except Exception as e:
            logger.exception("pers list failed")
            msg = f"❌ 读取失败：{e}"
        yield event.plain_result(msg + "\n\n用法：/pers show <序号>；/pers edit <序号> <新提示词>")

    @pers.command("show")
    async def pers_show(self, event: AstrMessageEvent, index: int):
        p = self._persona(index)
        yield event.plain_result(f"📄 {p.name}\n\n{p.prompt}" if p else f"❌ 序号 {index} 不存在。")

    @pers.command("edit")
    async def pers_edit(self, event: AstrMessageEvent, index: int, prompt: str):
        p, prompt = self._persona(index), (prompt or "").strip()
        if not p:
            yield event.plain_result(f"❌ 序号 {index} 不存在。")
        elif not prompt:
            yield event.plain_result("❌ 新提示词不能为空。")
        else:
            self._set_persona(p.id, prompt)
            yield event.plain_result(f"✅ 已更新 {p.name}。")

    @filter.llm_tool(name="pers_list")
    async def tool_pers_list(self, event: AstrMessageEvent) -> str:
        """供 LLM 调用：列出所有人格设定，返回序号和名称。"""
        try:
            rows = self._personas()
            return "\n".join(f"{i}. {p.name}" for i, p in enumerate(rows, 1)) or "当前没有人格设定。"
        except Exception as e:
            logger.exception("tool pers_list failed")
            return f"错误：{e}"

    @filter.llm_tool(name="pers_get")
    async def tool_pers_get(self, event: AstrMessageEvent, index: int) -> str:
        """供 LLM 调用：获取指定序号人格的系统提示词全文。

        Args:
            index(int): 人格序号，从 1 开始。
        """
        p = self._persona(index)
        return f"【{p.name}】\n{p.prompt}" if p else f"错误：序号 {index} 不存在。"

    @filter.llm_tool(name="pers_set")
    async def tool_pers_set(self, event: AstrMessageEvent, index: int, new_prompt: str) -> str:
        """供 LLM 调用：修改指定序号人格的系统提示词（全文替换）。

        Args:
            index(int): 人格序号，从 1 开始。
            new_prompt(str): 新的完整系统提示词。
        """
        p, new_prompt = self._persona(index), (new_prompt or "").strip()
        if not p:
            return f"错误：序号 {index} 不存在。"
        if not new_prompt:
            return "错误：新提示词不能为空。"
        self._set_persona(p.id, new_prompt)
        return f"✅ 已更新 {p.name}。"

    # ---------- conversation ----------
    @staticmethod
    def _title(x: Any) -> str:
        return str(x) if x not in (None, "") else "None"

    @staticmethod
    def _safe_name(name: str) -> str:
        name = name or "None"
        for ch in '<>:"/\\|?*\n\r\t':
            name = name.replace(ch, "_")
        return (name.strip(" .") or "None")[:120]

    @staticmethod
    def _content(raw: Any) -> list[dict[str, Any]]:
        data = json.loads(raw) if isinstance(raw, str) and raw else raw
        return data if isinstance(data, list) else []

    @staticmethod
    def _text(msg: dict[str, Any], final_only: bool = False) -> str:
        content, parts = msg.get("content"), []
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, str) and not final_only:
                    parts.append(item)
                elif isinstance(item, dict):
                    typ = item.get("type")
                    if typ == "text":
                        parts.append(str(item.get("text") or ""))
                    elif typ and not final_only:
                        parts.append(f"[{typ}]")
        return "\n".join(x for x in parts if x).strip()

    def _conv_row(self, inner_id: int) -> sqlite3.Row | None:
        with closing(self._db()) as db:
            return db.execute(
                "SELECT inner_conversation_id, conversation_id, platform_id, user_id, title, content, updated_at FROM conversations WHERE inner_conversation_id=?",
                (inner_id,),
            ).fetchone()

    def _conv_rows(self) -> list[sqlite3.Row]:
        with closing(self._db()) as db:
            return db.execute("SELECT inner_conversation_id, platform_id, title FROM conversations ORDER BY inner_conversation_id").fetchall()

    def _rounds(self, inner_id: int) -> list[Round]:
        row = self._conv_row(inner_id)
        if not row:
            raise ValueError(f"inner_id {inner_id} 不存在")
        msgs = self._content(row["content"])
        starts = [i for i, m in enumerate(msgs) if isinstance(m, dict) and m.get("role") == "user"]
        result: list[Round] = []
        for n, start in enumerate(starts, 1):
            end, users, bots = starts[n] if n < len(starts) else len(msgs), [], []
            for m in msgs[start:end]:
                if not isinstance(m, dict):
                    continue
                if m.get("role") == "user":
                    users.append(self._text(m))
                elif m.get("role") == "assistant":
                    text = self._text(m, True)
                    if text:
                        bots.append(text)
            result.append(Round(n, inner_id, start, end, "\n".join(users).strip(), "\n\n".join(bots).strip()))
        return result

    def _current_round(self, event: AstrMessageEvent, conv_id: int) -> Round:
        inner_id = self.current_conv.get(self._key(event))
        if inner_id is None:
            raise ValueError("请先执行 /conv convlist <inner_id> 选择一个会话")
        rounds = self._rounds(inner_id)
        if not 1 <= conv_id <= len(rounds):
            raise ValueError(f"conv_id {conv_id} 不存在，当前会话共有 {len(rounds)} 轮")
        return rounds[conv_id - 1]

    def _export(self, inner_id: int, rounds: list[Round]) -> Path:
        row = self._conv_row(inner_id)
        if not row:
            raise ValueError(f"inner_id {inner_id} 不存在")
        title = self._title(row["title"])
        path = self.output_dir / f"{self._safe_name(title)}.json"
        if path.exists():
            path = path.with_name(f"{path.stem}_{datetime.now():%Y%m%d_%H%M%S}{path.suffix}")
        payload = {
            "inner_id": inner_id,
            "conversation_id": row["conversation_id"],
            "platform": row["platform_id"],
            "user_id": row["user_id"],
            "title": None if title == "None" else title,
            "updated_at": row["updated_at"],
            "round_count": len(rounds),
            "rounds": [{"conv_id": r.conv_id, "user": r.user, "assistant": r.assistant} for r in rounds],
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def _delete_from(self, event: AstrMessageEvent, conv_id: int) -> tuple[int, int]:
        r = self._current_round(event, conv_id)
        row = self._conv_row(r.inner_id)
        msgs = self._content(row["content"] if row else "[]")
        new_msgs = msgs[:r.start]
        with closing(self._db()) as db:
            db.execute(
                "UPDATE conversations SET content=?, updated_at=CURRENT_TIMESTAMP WHERE inner_conversation_id=?",
                (json.dumps(new_msgs, ensure_ascii=False), r.inner_id),
            )
            db.commit()
        return len(msgs) - len(new_msgs), len(new_msgs)

    @filter.command_group("conv")
    def conv(self):
        """会话管理：/conv list|convlist|convshow|convout|convdel"""
        pass

    @conv.command("list")
    async def conv_list(self, event: AstrMessageEvent, scope: str = "all"):
        if scope != "all":
            yield event.plain_result("用法：/conv list all")
            return
        try:
            rows = self._conv_rows()
            lines = ["📋 会话列表", f"总数：{len(rows)}", ""]
            for r in rows:
                lines += [f"#{r['inner_conversation_id']}  {self._title(r['title'])}", f"  平台：{r['platform_id']}", ""]
            yield event.plain_result(("\n".join(lines).rstrip() if rows else "📭 暂无会话") + "\n\n用法：/conv convlist <inner_id>")
        except Exception as e:
            logger.exception("conv list failed")
            yield event.plain_result(f"❌ 读取失败：{e}")

    @conv.command("convlist")
    async def conv_round_list(self, event: AstrMessageEvent, inner_id: int):
        try:
            inner_id = int(inner_id)
            row = self._conv_row(inner_id)
            if not row:
                yield event.plain_result(f"❌ inner_id {inner_id} 不存在")
                return
            rounds = self._rounds(inner_id)
            self.current_conv[self._key(event)] = inner_id
            lines = ["📚 会话轮次", f"inner_id：{inner_id}", f"平台：{row['platform_id']}", f"标题：{self._title(row['title'])}", f"轮数：{len(rounds)}", ""]
            for r in rounds:
                lines += [f"#{r.conv_id}", f"  👤 用户：{self._brief(r.user, 50)}", f"  🤖 助手：{self._brief(r.assistant, 50)}", ""]
            yield event.plain_result(("\n".join(lines).rstrip() if rounds else "暂无轮次") + "\n\n用法：/conv convshow <conv_id>；/conv convout [conv_id]；/conv convdel <conv_id>")
        except Exception as e:
            logger.exception("convlist failed")
            yield event.plain_result(f"❌ 读取失败：{e}")

    @conv.command("convshow")
    async def conv_show(self, event: AstrMessageEvent, conv_id: int):
        try:
            r = self._current_round(event, int(conv_id))
            yield event.plain_result(f"inner_id={r.inner_id} conv_id={r.conv_id}\n用户：{self._brief(r.user)}\n助手：{self._brief(r.assistant)}")
        except Exception as e:
            yield event.plain_result(f"❌ {e}")

    @conv.command("convout")
    async def conv_out(self, event: AstrMessageEvent, conv_id: int | None = None):
        try:
            inner_id = self.current_conv.get(self._key(event))
            if inner_id is None:
                yield event.plain_result("❌ 请先执行 /conv convlist <inner_id> 选择一个会话")
                return
            rounds = self._rounds(inner_id)
            if conv_id is None:
                path = self._export(inner_id, rounds)
                yield event.plain_result(f"✅ 已导出 JSON。\ninner_id={inner_id}\n轮次数={len(rounds)}\n路径：{path}")
            else:
                r = self._current_round(event, int(conv_id))
                yield event.plain_result(f"【conv_id={r.conv_id}】\n用户：\n{r.user or '(空)'}\n\n助手：\n{r.assistant or '(空)'}")
        except Exception as e:
            logger.exception("convout failed")
            yield event.plain_result(f"❌ 输出失败：{e}")

    @conv.command("convdel")
    async def conv_del(self, event: AstrMessageEvent, conv_id: int):
        try:
            deleted, remain = self._delete_from(event, int(conv_id))
            yield event.plain_result(f"✅ 已删除 conv_id={conv_id} 及之后内容。\n删除消息数：{deleted}\n剩余消息数：{remain}")
        except Exception as e:
            logger.exception("convdel failed")
            yield event.plain_result(f"❌ 删除失败：{e}")
