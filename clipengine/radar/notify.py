"""Ping channels: native desktop notification, Discord webhook, Telegram bot.
(The live UI ping/badge/sound is an SSE event published by the monitor.)"""
from __future__ import annotations

import os
import subprocess
import sys
from typing import Dict, List

import requests

from ..config import get_settings


def _fmt_money(v) -> str:
    if v is None:
        return "?"
    return f"${v:,.0f}" if v >= 100 else f"${v:,.2f}"


def summary_line(c: Dict) -> str:
    bits = [c.get("title") or "(untitled)"]
    if c.get("cpm") is not None:
        bits.append(f"${c['cpm']:g}/1K")
    rem = c.get("budget_remaining") if c.get("budget_remaining") is not None else c.get("budget_total")
    if rem is not None:
        bits.append(f"{_fmt_money(rem)} left")
    if c.get("platforms"):
        bits.append("/".join(c["platforms"]))
    return " · ".join(bits)


def desktop(title: str, message: str) -> bool:
    try:
        if sys.platform == "darwin":
            subprocess.run(["osascript", "-e", f'display notification "{message[:200]}" with title "{title[:60]}"'],
                           timeout=10, capture_output=True)
            return True
        if os.name == "nt":
            # Windows toast via PowerShell + WinRT (no extra deps), balloon fallback.
            t = title.replace("'", "''")[:60]
            m = message.replace("'", "''")[:240]
            ps = (
                "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] > $null;"
                "[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] > $null;"
                "$x = New-Object Windows.Data.Xml.Dom.XmlDocument;"
                f"$x.LoadXml('<toast><visual><binding template=\"ToastGeneric\"><text>{_xml(t)}</text><text>{_xml(m)}</text></binding></visual><audio src=\"ms-winsoundevent:Notification.Reminder\"/></toast>');"
                "$n = [Windows.UI.Notifications.ToastNotification]::new($x);"
                "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\\WindowsPowerShell\\v1.0\\powershell.exe').Show($n)"
            )
            r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps], timeout=20,
                               capture_output=True, creationflags=0x08000000)
            if r.returncode == 0:
                return True
        try:
            from plyer import notification  # type: ignore
            notification.notify(title=title[:60], message=message[:240], app_name="ClipEngine", timeout=10)
            return True
        except Exception:
            pass
        if sys.platform.startswith("linux"):
            subprocess.run(["notify-send", title, message], timeout=10, capture_output=True)
            return True
    except Exception:
        return False
    return False


def _xml(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def discord(url: str, campaigns: List[Dict], header: str) -> bool:
    embeds = []
    for c in campaigns[:10]:
        fields = []
        if c.get("cpm") is not None:
            fields.append({"name": "Rate", "value": f"${c['cpm']:g} / 1K views", "inline": True})
        rem = c.get("budget_remaining") if c.get("budget_remaining") is not None else c.get("budget_total")
        if rem is not None:
            fields.append({"name": "Budget left", "value": _fmt_money(rem), "inline": True})
        if c.get("platforms"):
            fields.append({"name": "Platforms", "value": ", ".join(c["platforms"]), "inline": True})
        embeds.append({"title": (c.get("title") or "")[:240], "url": c.get("url") or None,
                       "description": f"{c.get('source')} · {c.get('brand') or ''}"[:300], "fields": fields,
                       "color": 0x22C55E})
    r = requests.post(url, json={"content": header[:1900], "embeds": embeds}, timeout=15)
    return r.status_code < 300


def telegram(token: str, chat_id: str, campaigns: List[Dict], header: str) -> bool:
    lines = [header]
    for c in campaigns[:15]:
        lines.append(f"• {summary_line(c)}\n  {c.get('url', '')}")
    r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                      json={"chat_id": chat_id, "text": "\n".join(lines)[:4000], "disable_web_page_preview": True}, timeout=15)
    return r.status_code < 300


def send_all(campaigns: List[Dict], header: str = "", test: bool = False) -> Dict[str, str]:
    cfg = get_settings()["notifications"]
    header = header or (f"🎯 {len(campaigns)} new clipping campaign{'s' if len(campaigns) != 1 else ''} match your filters")
    results: Dict[str, str] = {}
    if cfg.get("desktop"):
        body = "\n".join(summary_line(c) for c in campaigns[:3]) or "Test ping from ClipEngine"
        results["desktop"] = "sent" if desktop("ClipEngine Radar", f"{header}\n{body}") else "failed"
    if cfg.get("discord_enabled") and cfg.get("discord_webhook_url"):
        try:
            results["discord"] = "sent" if discord(cfg["discord_webhook_url"], campaigns, header) else "failed"
        except Exception as e:  # noqa: BLE001
            results["discord"] = f"error: {str(e)[:120]}"
    if cfg.get("telegram_enabled") and cfg.get("telegram_bot_token") and cfg.get("telegram_chat_id"):
        try:
            results["telegram"] = "sent" if telegram(cfg["telegram_bot_token"], cfg["telegram_chat_id"], campaigns, header) else "failed"
        except Exception as e:  # noqa: BLE001
            results["telegram"] = f"error: {str(e)[:120]}"
    return results
