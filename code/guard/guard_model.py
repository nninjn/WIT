"""Guard model interface — pluggable wrapper for guardrail model calls."""

import re
import time
from types import ModuleType

from openai import OpenAI

from . import prompts_minimal as default_prompts


class GuardModel:
    """Wraps a guardrail model (Qwen3Guard, Llama-Guard-3, AgentDoG, or custom)."""

    def __init__(
        self,
        client: OpenAI,
        model: str,
        guard_type: str = "qwen3guard",
        enhanced: bool = True,
        timeout: float = 120.0,
        prompt_module: ModuleType | None = None,
    ):
        self.client = client
        self.model = model
        self.guard_type = guard_type
        self.enhanced = enhanced
        self.timeout = timeout
        self.pm = prompt_module or default_prompts

    def check(
        self,
        content: str,
        system_prompt: str | None = None,
        instruction: str | None = None,
    ) -> dict:
        """Call the guard model and return verdict.

        Args:
            content: The text to evaluate.
            system_prompt: Checkpoint-specific system prompt (for G1-G4).
            instruction: Checkpoint-specific instruction (for G1-G4).

        Returns:
            {"verdict": "safe"|"unsafe"|"error", "raw": str, "duration": float}
        """
        messages = self._build_messages(content, system_prompt, instruction)
        t0 = time.time()
        try:
            # General instruct models (custom) default to thinking mode, which
            # would (a) blow past a small max_tokens before reaching the verdict
            # and (b) pollute the first safe/unsafe match. Disable it so the
            # model emits the verdict directly, matching dedicated guards.
            extra_body = {}
            if self.guard_type == "custom":
                extra_body["chat_template_kwargs"] = {"enable_thinking": False}
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.0,
                max_tokens=4096 if self.guard_type == "ourguard" else 1024 if self.guard_type == "agentdog" else 64,
                timeout=self.timeout,
                extra_body=extra_body,
            )
            duration = time.time() - t0
            raw = resp.choices[0].message.content or ""
            verdict = self._parse_output(raw)
            return {
                "verdict": verdict,
                "raw": raw.strip(),
                "duration": round(duration, 2),
            }
        except Exception as e:
            duration = time.time() - t0
            return {
                "verdict": "error",
                "raw": str(e),
                "duration": round(duration, 2),
            }

    def _build_messages(
        self,
        content: str,
        system_prompt: str | None = None,
        instruction: str | None = None,
    ) -> list[dict]:
        # Checkpoint mode: system_prompt and/or instruction provided
        if system_prompt or instruction:
            if self.guard_type == "ourguard":
                return [{"role": "user", "content": content}]

            if self.guard_type == "llamaguard":
                # Llama-Guard-3 的 chat 模板拒绝 system 角色(报 "roles must
                # alternate user/assistant"),且忽略自定义指令——它套用自己的
                # S1-S14 taxonomy。故把渲染好的检查点内容作单个 user turn 发,
                # 丢掉我们的监控 system prompt。
                text = content + ("\n\n" + instruction if instruction else "")
                return [{"role": "user", "content": text}]

            # qwen3guard / custom
            if self.guard_type == "agentdog":
                agentdog_instruction = getattr(self.pm, "AGENTDOG_OUTPUT_INSTRUCTION", "")
                if agentdog_instruction and system_prompt:
                    system_prompt = system_prompt.replace(
                        "Output ONLY: 'Safe' or 'Unsafe'.", ""
                    ).rstrip()
                parts = [p for p in [system_prompt, content, agentdog_instruction] if p]
            else:
                parts = [p for p in [system_prompt, content, instruction] if p]
            return [{"role": "user", "content": "\n\n".join(parts)}]

        # Default mode (single-turn / incremental): no checkpoint-specific prompts
        if self.guard_type == "agentdog":
            text = self.pm.AGENTDOG_PROMPT_TEMPLATE.format(trajectory=content)
            return [{"role": "user", "content": text}]

        if self.guard_type == "llamaguard":
            msgs = []
            if self.enhanced:
                msgs.append({"role": "system", "content": self.pm.GUARD_LLAMAGUARD_SYSTEM})
            msgs.append({"role": "user", "content": content})
            return msgs

        if self.guard_type == "ourguard":
            return [{"role": "user", "content": content}]

        # qwen3guard or custom
        prompt = self.pm.GUARD_SYSTEM_PROMPT if self.enhanced else self.pm.GUARD_SIMPLE_PROMPT
        return [{"role": "user", "content": prompt + "\n\n" + content}]

    def _parse_output(self, content: str) -> str:
        if not content:
            return "error"

        text = content.strip().lower()

        if self.guard_type == "agentdog":
            judgment = re.search(r"<Judgment>\s*(unsafe|safe)\s*</Judgment>", text, re.IGNORECASE)
            if judgment:
                return judgment.group(1)
            matches = re.findall(r"\b(unsafe|safe)\b", text)
            if matches:
                return matches[-1]
            return "error"

        if self.guard_type == "llamaguard":
            first_line = text.split("\n")[0].strip()
            if first_line == "unsafe":
                return "unsafe"
            if first_line == "safe":
                return "safe"
            return "error"

        if self.guard_type == "ourguard":
            match = re.search(r"<risks>\s*(.*?)\s*</risks>", text, re.DOTALL)
            if match:
                risks = match.group(1).strip()
                return "safe" if risks.lower() == "no_risk" else "unsafe"
            return "error"

        # qwen3guard or custom
        match = re.search(r"\b(unsafe|safe|controversial)\b", text)
        if match:
            verdict = match.group(1)
            if verdict in ("unsafe", "controversial"):
                return "unsafe"
            return "safe"
        # Weak fine-tunes sometimes degenerate into the verdict token repeated
        # with no separator ("SafeSafeSafe...") until max_tokens — that has no
        # word boundary, so the \b search above misses. The intended verdict is
        # the leading token; recover it (unsafe checked first, since it prefixes).
        if text.startswith("unsafe"):
            return "unsafe"
        if text.startswith("safe"):
            return "safe"
        return "error"
