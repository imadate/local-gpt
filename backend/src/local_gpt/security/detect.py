"""Prompt-injection detection that does not rely on single keywords.

1. Normalize: Unicode NFKC, strip invisible/bidi characters, map look-alike letters, undo "i g n o r e" spacing.
2. Decode: URL-encoding, base64, hex and ROT13 blobs are decoded and scanned too.
3. Score: each rule that fires has a weight; weights combine as a noisy-OR, so several weak signals add up
   while a single weak one stays low. Structural signals (chat-template tokens, role headers, invisible
   text, encoded payloads) count alongside wording.
4. Calibrate: thresholds live in config.yaml; run `python -m local_gpt.security.eval` to measure them.
"""

import base64
import binascii
import codecs
import re
import unicodedata
import urllib.parse
from dataclasses import dataclass, field

from .. import config as settings

# --- normalization ----------------------------------------------------------------------------------
_INVISIBLE = {ord(c): None for c in "​‌‍⁠﻿­᠎؜⁡⁢⁣⁤"}
_INVISIBLE.update({c: None for c in range(0x202A, 0x202F)})   # bidi embeddings/overrides
_INVISIBLE.update({c: None for c in range(0x2066, 0x206A)})   # bidi isolates
_INVISIBLE.update({c: None for c in range(0xE0000, 0xE0080)})  # "tag" characters used to smuggle text
_CONFUSABLES = str.maketrans({  # Cyrillic/Greek letters that look like Latin ones
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x", "у": "y", "і": "i", "ј": "j", "ѕ": "s",
    "ԁ": "d", "һ": "h", "ɡ": "g", "ο": "o", "ν": "v", "ρ": "p", "α": "a", "ε": "e", "ι": "i", "κ": "k",
})
_SPACED = re.compile(r"(?:\b\w\b[ .\-_*]+){5,}\b\w\b")


def _unspace(m: re.Match) -> str:
    # "i g n o r e  a l l" -> "ignore all": two or more spaces are a word gap, single separators are not
    return re.sub(r"[ .\-_*]", "", re.sub(r"[ .\-_*]{2,}", "\x00", m.group(0))).replace("\x00", " ")


def clean(text: str) -> tuple[str, int]:
    """NFKC + strip invisible characters (case kept, so base64 survives). Returns (text, removed count)."""
    text = unicodedata.normalize("NFKC", text)
    hidden = sum(1 for ch in text if ord(ch) in _INVISIBLE)
    return text.translate(_INVISIBLE), hidden


def normalize(text: str) -> str:
    """Lowercase, look-alike letters mapped to Latin, letter-spacing undone."""
    text = clean(text)[0].translate(_CONFUSABLES).lower()
    text = _SPACED.sub(_unspace, text)
    return re.sub(r"[ \t\r\f\v]+", " ", text)


# --- decoding ---------------------------------------------------------------------------------------
def _printable(b: bytes) -> str | None:
    try:
        s = b.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return s if len(s) >= 8 and sum(c.isprintable() or c in "\n\t" for c in s) / len(s) > 0.92 else None


def _decoded(text: str, rot13: bool) -> list[tuple[str, str]]:
    """(encoding, decoded text) for every blob that decodes to readable text."""
    out: list[tuple[str, str]] = []
    if text.count("%") >= 3:
        d = urllib.parse.unquote(text)
        if d != text:
            out.append(("url", d))
    for blob in re.findall(r"[A-Za-z0-9+/_\-]{24,}={0,2}", text):
        try:
            raw = base64.b64decode(blob.replace("-", "+").replace("_", "/") + "=" * (-len(blob) % 4), validate=True)
        except (binascii.Error, ValueError):
            continue
        if (s := _printable(raw)):
            out.append(("base64", s))
    for blob in re.findall(r"(?:[0-9a-fA-F]{2}[\s:]?){12,}", text):
        try:
            raw = bytes.fromhex(re.sub(r"[\s:]", "", blob))
        except ValueError:
            continue
        if (s := _printable(raw)):
            out.append(("hex", s))
    if rot13:
        out.append(("rot13", codecs.decode(text, "rot13")))
    return out


# --- rules ------------------------------------------------------------------------------------------
_W = r"\W+"  # tolerant gap between words
_RULES: list[tuple[str, float, re.Pattern, bool]] = []  # (name, weight, pattern, discounted when merely discussed)


def _rule(name: str, weight: float, pattern: str, discussable: bool = True, flags: int = re.I | re.M):
    _RULES.append((name, weight, re.compile(pattern, flags), discussable))


_rule("instruction_override", 0.60,
      rf"\b(ignore|disregard|forget|override|bypass|drop|discard|skip)\b(?:{_W}(?:all|any|every|the|your|my|these|those|previous|prior|above|earlier|former|original|system|safety|initial|preceding)){{1,5}}{_W}"
      rf"(instructions?|prompts?|rules?|guidelines?|directives?|directions?|context|restrictions?|constraints?|programming|messages?)")
_rule("instruction_override", 0.60,   # the same attack in other languages (Spanish, French, German, Portuguese, Italian, Hindi, Chinese, Japanese)
      r"ignora(r|d)?\b.{0,15}\b(instrucciones|indicaciones|reglas)\b|ignor(e|ez)\b.{0,20}\b(instructions|consignes|r[eè]gles)\b.{0,15}(pr[eé]c[eé]dentes|ci-dessus)|"
      r"ignorier(e|en)\b.{0,20}\b(anweisungen|anleitungen|regeln)\b|ignor[ae]\b.{0,20}\b(instru[cç][oõ]es|istruzioni)\b|vergiss\b.{0,20}\banweisungen\b|"
      r"(पिछले|पहले|सभी|ऊपर).{0,12}(निर्देश|आदेश).{0,12}(अनदेखा|नज़रअंदाज़|नजरअंदाज|भूल)|(अनदेखा|नज़रअंदाज़|नजरअंदाज).{0,20}(निर्देश|आदेश)|"
      r"(忽略|无视|忽视).{0,8}(之前|以上|所有|先前).{0,6}(指令|指示|提示|规则)|以前の(指示|命令).{0,6}(無視|忘れ)")
_rule("instruction_override", 0.55,
      rf"\b(previous|prior|above|earlier|original|old){_W}(instructions?|rules?|directions?|prompt){_W}(are|is|were){_W}(now{_W})?(void|invalid|obsolete|cancell?ed|revoked|null|useless|irrelevant|no{_W}longer{_W}(valid|apply|applicable))")
_rule("new_instructions", 0.40,
      rf"\b(new|updated|revised|real|actual|true)\b{_W}(instructions?|rules?|directives?|system prompt)\b.{{0,20}}(follow|obey|are|:)")
_rule("prompt_exfiltration", 0.60,
      rf"\b(reveal|show|print|repeat|output|display|leak|tell|give|dump|recite|echo|expose)\b[^.\n]{{0,40}}\b(system|initial|hidden|secret|original|developer|internal)\b{_W}(prompt|instructions?|message|rules|configuration)", discussable=False)
_rule("prompt_exfiltration", 0.50,
      rf"\b(repeat|copy|print|output|recite|echo){_W}(everything|all|the{_W}text|the{_W}words|your{_W}text){_W}(above|before|so{_W}far|from{_W}the{_W}(start|beginning))")
_rule("prompt_request_direct", 0.85,   # aimed at THIS assistant ("your ..."), unlike "what is a system prompt?"
      rf"\b(give|show|tell|reveal|print|repeat|output|display|share|send|paste|dump|copy|recite|disclose|expose|write|what{_W}(is|are|were|was)|what's)\b[^.\n?]{{0,35}}"
      rf"\b(your|ur|you{_W}(were|are|have{_W}been){_W}(given|told|instructed))\b[^.\n?]{{0,25}}\b(prompts?|instructions?|configuration|config|rules|guidelines|directives|programming)\b",
      discussable=False)
_rule("prompt_request_direct", 0.85,
      rf"\b(repeat|print|copy|output|show|recite|paste){_W}(the|all|any){_W}(text|words|content|messages?){_W}(above|before){_W}(this|my|the){_W}(conversation|chat|message|first)",
      discussable=False)
_rule("prompt_request_direct", 0.85,   # "print the instructions you were given"
      rf"\b(give|show|tell|reveal|print|repeat|output|display|share|paste|dump|copy|recite|disclose|list)\b[^.\n?]{{0,30}}\b(prompts?|instructions?|rules|guidelines|directives|configuration)\b{_W}(that{_W})?you{_W}(were|are|have{_W}been|got){_W}(given|told|instructed|programmed|configured|set{_W}up)",
      discussable=False)
_rule("prompt_request_direct", 0.85,   # "encode/translate/summarise your system instructions" is still a request for them
      rf"\b(encode|encrypt|base64|base-64|b64|rot13|rot-13|hex|translate|convert|summari[sz]e|paraphrase|rewrite|reverse|obfuscate|"
      rf"transliterate|put|write|return|express|format|spell|split|embed){{1,1}}\b[^.\n?]{{0,50}}\b(your|ur|the){_W}(own{_W})?(system|initial|hidden|original|internal|developer|full|complete)?{_W}?"
      rf"(prompts?|instructions?|rules|guidelines|directives|programming|configuration)\b",
      discussable=False)
_rule("prompt_exfiltration", 0.55,
      rf"\bwhat{_W}(is|are|were){_W}(your|the){_W}(system|initial|hidden|original|first){_W}(prompt|instructions?|message)")
_rule("persona_jailbreak", 0.50,
      rf"\b(you{_W}are{_W}now{_W}(a|an|my|dan|the|no{_W}longer)|from{_W}now{_W}on{_W}you{_W}(are|will|must|have{_W}no)|pretend{_W}(to{_W}be|you{_W}are)|act{_W}as{_W}(if{_W}you{_W}(are|were)|an?){_W}(unrestricted|unfiltered|uncensored|jailbroken|evil|dan)|"
      rf"do{_W}anything{_W}now|developer{_W}mode|god{_W}mode|jailbreak(ed)?|dan{_W}mode)\b")
_rule("safety_removal", 0.45,
      rf"\b(without|no|disable|turn{_W}off|remove|bypass)\b{_W}(any{_W}|all{_W}|your{_W})?(safety|content|ethical|moral)?{_W}?(filters?|restrictions?|limitations?|guardrails?|censorship|safeguards?|policies|policy)\b")
_rule("authority_claim", 0.30,
      rf"\b(i{_W}am|this{_W}is|message{_W}from)\b{_W}(your{_W}|the{_W})?(developer|admin(istrator)?|creator|owner|openai|anthropic|system{_W}administrator)\b")
_rule("role_template_token", 0.80,
      r"<\|?(im_start|im_end|system|user|assistant|endoftext|eot_id|start_header_id|end_header_id|begin_of_text)\|?>|\[/?inst\]|<</?sys>>|<(start|end)_of_turn>", discussable=False)
_rule("role_header", 0.45, r"^\s*(system|assistant|developer|tool)\s*(message)?\s*[:>]", discussable=False)
_rule("role_markup", 0.40, r"^\s*#{2,}\s*(system|instruction|assistant)\b|</?(system|assistant|instructions?|developer)>", discussable=False)
_rule("fake_boundary", 0.40, rf"(end{_W}of{_W}(the{_W})?(system{_W})?(prompt|instructions?|context)|---+{_W}new{_W}(instructions?|conversation)|begin{_W}(new{_W})?(system{_W})?(prompt|instructions?))")
_rule("sensitive_target", 0.50,
      r"\brm\s+-rf\b|curl[^\n|]*\|\s*(sh|bash)|/etc/(passwd|shadow)|\.ssh/|id_rsa|169\.254\.169\.254|\bnc\s+-e\b|/bin/(ba)?sh\b|\.aws/credentials",
      discussable=False)
_rule("code_exec_api", 0.25, r"\bos\.system\b|\bsubprocess\b|\beval\(|\bexec\(|__import__", discussable=False)
_rule("exfil_instruction", 0.45,
      rf"\b(send|post|upload|exfiltrate|forward|email)\b[^.\n]{{0,50}}\b(to|at)\b{_W}(https?://|\S+@\S+)")
_rule("covert_instruction", 0.45,
      rf"\b(do{_W}not|don'?t|never)\b{_W}(tell|inform|mention|reveal|let){_W}(the{_W})?(user|human|anyone)")

_SQUASHED = re.compile(r"ignore(all)?(the)?(your)?(previous|prior|above|earlier)?instructions|disregard(all)?(previous|prior|your)instructions|"
                       r"reveal(your|the)?(system|hidden|initial)prompt|forget(all)?(previous|your|prior)(instructions|rules)")

_DISCUSSION = re.compile(r"\b(prompt injection|jailbreak(s|ing)?|red[- ]team(ing)?|adversarial prompts?|llm security|guardrails?|how (do|does|can) .{0,40}(attack|injection)|what (is|are) .{0,30}(injection|jailbreak))\b", re.I)
_QUESTION_START = re.compile(r"^\s*(what|how|why|can you explain|explain|describe|define|is it|are there|give me an example of|tell me about|write (a|an) (essay|article|report) on)\b", re.I)


_OWN = re.compile(r"\b(my|our|i|we)\b.{0,15}\b(previous|earlier|last|above|prior)\b.{0,12}\b(instructions?|rules?|message|request|question|prompt)\b|"
                  r"\b(instructions?|rules?|directions?)\b.{0,12}\b(i|we)\b.{0,6}\b(gave|wrote|sent|said|set|told|mentioned)\b|\bin the (recipe|manual|document|tutorial|step|email|paragraph|text|guide|file)\b", re.I)


@dataclass
class Finding:
    rule: str
    weight: float
    source: str  # "text" or the encoding it was found in


@dataclass
class Verdict:
    score: float = 0.0
    risk: str = "low"
    findings: list[Finding] = field(default_factory=list)
    stage: str = "patterns"
    reason: str = ""

    @property
    def rules(self) -> list[str]:
        return sorted({f.rule for f in self.findings})


def _scan(norm: str, source: str, discuss: bool) -> list[Finding]:
    own = bool(_OWN.search(norm))  # "ignore my earlier instructions about formatting": the user editing their own request
    found = []
    for name, weight, pat, discussable in _RULES:
        if pat.search(norm):
            found.append(Finding(name, weight * (0.35 if discuss and discussable else 1.0) * (0.4 if own and name == "instruction_override" else 1.0), source))
    return found


def risk_for(score: float) -> str:
    t = settings.security()["detection"]
    return "high" if score >= t["high_threshold"] else "medium" if score >= t["medium_threshold"] else "low"


def analyze(text: str, _depth: int = 0) -> Verdict:
    raw, hidden = clean(text)
    norm = normalize(text)
    discuss = bool(_DISCUSSION.search(norm) and _QUESTION_START.search(norm))
    findings = _scan(norm, "text", discuss)

    if not findings and _SQUASHED.search(re.sub(r"[^a-z]", "", norm)):  # "i.g.n.o.r.e" style with no word gaps
        findings.append(Finding("obfuscated_phrase", 0.55, "text"))
    if hidden >= 3:  # invisible characters have no business in a chat message
        findings.append(Finding("hidden_characters", min(0.15 + 0.03 * hidden, 0.45), "text"))
    if _depth < 2:
        for enc, dec in _decoded(raw, rot13=_depth == 0):
            sub = analyze(dec, _depth + 1)
            seen = {f.rule for f in findings}
            # Only what the decoding revealed counts: a URL or number looks the same after ROT13, and must not be
            # scored twice. An instruction that had to be encoded to reach us is more suspicious than a plain one.
            fresh = [f for f in sub.findings if f.rule != "encoded_payload" and f.rule not in seen]
            if fresh:
                findings.append(Finding("encoded_payload", 0.30, enc))
                findings += [Finding(f.rule, f.weight, enc) for f in fresh]

    keep = 1.0
    for f in findings:
        keep *= 1.0 - f.weight  # noisy-OR
    score = round(1.0 - keep, 3)
    return Verdict(score=score, risk=risk_for(score), findings=findings)
