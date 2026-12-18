from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from .engine import HotelEngine

if TYPE_CHECKING:
    from .demo import DemoController

DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Azzurro Hotel Helper — Live Reception Board</title>
<style>
  :root {
    --bg: #f4f6f9;
    --card: #ffffff;
    --ink: #111827;
    --muted: #4b5563;
    --border: #d1d5db;
    --blue-bg: #dbeafe; --blue-bd: #2563eb; --blue-tx: #1e3a8a;
    --green-bg: #dcfce7; --green-bd: #16a34a; --green-tx: #14532d;
    --amber-bg: #fef3c7; --amber-bd: #d97706; --amber-tx: #78350f;
    --purple-bg: #ede9fe; --purple-bd: #7c3aed; --purple-tx: #4c1d95;
    --red-bg: #fee2e2; --red-bd: #dc2626; --red-tx: #7f1d1d;
    --teal-bg: #ccfbf1; --teal-bd: #0d9488; --teal-tx: #134e4a;
    --slate-bg: #e2e8f0; --slate-bd: #64748b; --slate-tx: #1e293b;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    background: var(--bg);
    color: var(--ink);
    font-size: 16px;
    line-height: 1.45;
  }
  .wrap { max-width: 1460px; margin: 0 auto; padding: 16px; }

  /* Top Bar */
  .topbar {
    background: #0f172a;
    color: #ffffff;
    border-radius: 14px;
    padding: 16px 20px;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
    margin-bottom: 16px;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.15);
  }
  .brand h1 { margin: 0; font-size: 22px; font-weight: 800; letter-spacing: -0.2px; }
  .brand .sub { font-size: 14px; color: #cbd5e1; margin-top: 2px; }

  .clock-box { min-width: 260px; flex: 1 1 280px; max-width: 420px; }
  .clock-row { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 6px; }
  .clock-big { font-size: 30px; font-weight: 800; color: #38bdf8; }
  .progress-track {
    height: 12px;
    background: #334155;
    border-radius: 999px;
    overflow: hidden;
  }
  .progress-fill {
    height: 100%;
    background: linear-gradient(90deg, #38bdf8, #34d399);
    transition: width 0.35s ease;
  }

  .top-actions { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 6px 12px;
    border-radius: 999px;
    font-size: 14px;
    font-weight: 700;
    border: 2px solid transparent;
  }
  .pill-ok { background: #065f46; color: #ecfdf5; border-color: #34d399; }
  .pill-warn { background: #92400e; color: #fffbeb; border-color: #fbbf24; }
  .pill-err { background: #991b1b; color: #fef2f2; border-color: #f87171; }
  .pill-wait { background: #1e3a8a; color: #eff6ff; border-color: #60a5fa; }

  button {
    font-family: inherit;
    font-size: 15px;
    font-weight: 700;
    padding: 9px 14px;
    border-radius: 9px;
    border: 2px solid #cbd5e1;
    background: #ffffff;
    color: var(--ink);
    cursor: pointer;
    transition: transform 0.08s ease, background 0.12s ease;
  }
  button:hover { background: #f1f5f9; }
  button:active { transform: scale(0.98); }
  button.primary { background: #2563eb; color: #ffffff; border-color: #1d4ed8; }
  button.primary:hover { background: #1d4ed8; }
  button.danger { background: #dc2626; color: #ffffff; border-color: #b91c1c; }
  button.danger:hover { background: #b91c1c; }
  button.soft { background: #1e293b; color: #f8fafc; border-color: #475569; }
  button.soft:hover { background: #334155; }

  /* Demo strip */
  .demo-bar {
    background: #fef3c7;
    border: 2px solid #d97706;
    color: #78350f;
    border-radius: 12px;
    padding: 10px 16px;
    margin-bottom: 16px;
    display: none;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
  }

  /* Connection Error Banner */
  .conn-error {
    background: #fee2e2;
    border: 2px solid #dc2626;
    color: #7f1d1d;
    border-radius: 12px;
    padding: 12px 16px;
    margin-bottom: 16px;
    font-weight: 700;
    display: none;
  }

  /* Big Needs Attention Banner */
  .attention-banner {
    background: #fffbeb;
    border: 3px solid #d97706;
    border-radius: 14px;
    padding: 16px 20px;
    margin-bottom: 18px;
    box-shadow: 0 4px 14px rgba(217, 119, 6, 0.14);
  }
  .attention-banner.urgent {
    background: #fef2f2;
    border-color: #dc2626;
  }
  .attention-banner.calm {
    background: #f0fdf4;
    border-color: #16a34a;
  }
  .att-header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    margin-bottom: 8px;
  }
  .att-title { font-size: 20px; font-weight: 800; display: flex; align-items: center; gap: 8px; }
  .att-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 12px;
    margin-top: 10px;
  }
  .att-box {
    background: rgba(255, 255, 255, 0.85);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 12px;
  }
  .att-box strong { display: block; font-size: 13px; text-transform: uppercase; color: var(--muted); margin-bottom: 4px; }

  /* Layout Grid */
  .main-grid {
    display: grid;
    grid-template-columns: 1.45fr 1fr;
    gap: 18px;
    align-items: start;
  }
  @media (max-width: 1120px) { .main-grid { grid-template-columns: 1fr; } }

  .card {
    background: var(--card);
    border: 2px solid var(--border);
    border-radius: 14px;
    padding: 16px 18px;
    margin-bottom: 18px;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
  }
  .card-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    margin-bottom: 12px;
    flex-wrap: wrap;
  }
  .card h2 { margin: 0; font-size: 19px; font-weight: 800; color: var(--ink); }
  .card .hint { font-size: 14px; color: var(--muted); }

  /* 4x5 Room Map */
  .floor-block { margin-bottom: 12px; }
  .floor-label {
    font-size: 14px;
    font-weight: 800;
    color: var(--muted);
    margin-bottom: 6px;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .floor-row {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 10px;
  }
  @media (max-width: 820px) { .floor-row { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  .room-card {
    border: 2px solid var(--border);
    border-radius: 11px;
    padding: 10px;
    min-height: 112px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 6px;
  }
  .st-ready { background: var(--green-bg); border-color: var(--green-bd); color: var(--green-tx); }
  .st-occupied { background: var(--blue-bg); border-color: var(--blue-bd); color: var(--blue-tx); }
  .st-reserved { background: var(--teal-bg); border-color: var(--teal-bd); color: var(--teal-tx); }
  .st-needs_cleaning { background: var(--amber-bg); border-color: var(--amber-bd); color: var(--amber-tx); }
  .st-being_cleaned { background: var(--purple-bg); border-color: var(--purple-bd); color: var(--purple-tx); }
  .st-under_repair { background: var(--red-bg); border-color: var(--red-bd); color: var(--red-tx); }
  .st-unavailable { background: var(--slate-bg); border-color: var(--slate-bd); color: var(--slate-tx); }

  .room-top { display: flex; justify-content: space-between; align-items: center; gap: 4px; }
  .room-num { font-size: 20px; font-weight: 800; }
  .room-type { font-size: 13px; font-weight: 700; opacity: 0.9; }
  .room-status-line { font-size: 14px; font-weight: 800; display: flex; align-items: center; gap: 5px; }
  .room-sub { font-size: 13px; font-weight: 600; word-break: break-word; }
  .tag-mini {
    display: inline-block;
    font-size: 12px;
    font-weight: 700;
    padding: 2px 7px;
    border-radius: 6px;
    background: rgba(255, 255, 255, 0.78);
    border: 1px solid rgba(0, 0, 0, 0.18);
  }

  /* Checklist */
  .checklist { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 10px; }
  .check-item {
    border: 2px solid var(--border);
    border-radius: 10px;
    padding: 10px 12px;
    display: flex;
    align-items: flex-start;
    gap: 10px;
  }
  .check-ok { background: #f0fdf4; border-color: #16a34a; color: #14532d; }
  .check-bad { background: #fef2f2; border-color: #dc2626; color: #7f1d1d; }
  .check-icon { font-size: 20px; font-weight: 900; line-height: 1.1; }

  /* Staff Lanes */
  .lane {
    border: 2px solid var(--border);
    border-radius: 10px;
    padding: 10px 12px;
    margin-bottom: 10px;
    background: #f8fafc;
  }
  .lane-head { display: flex; justify-content: space-between; font-weight: 700; margin-bottom: 6px; }
  .lane-bar { height: 12px; background: #e2e8f0; border-radius: 999px; overflow: hidden; }
  .lane-fill { height: 100%; background: #7c3aed; transition: width 0.3s ease; }
  .lane-fill.rep { background: #dc2626; }

  /* Lists / Panels */
  .scroll-panel { max-height: 350px; overflow-y: auto; padding-right: 4px; }
  .item-row {
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 11px 12px;
    margin-bottom: 10px;
    background: #ffffff;
  }
  .item-row.urgent { border-color: #dc2626; background: #fef2f2; }
  .item-row.warn { border-color: #d97706; background: #fffbeb; }

  .badge {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 13px;
    font-weight: 700;
    border: 1px solid #cbd5e1;
    background: #f1f5f9;
    color: #1e293b;
  }
  .badge-red { background: #fee2e2; border-color: #dc2626; color: #7f1d1d; }
  .badge-amber { background: #fef3c7; border-color: #d97706; color: #78350f; }
  .badge-green { background: #dcfce7; border-color: #16a34a; color: #14532d; }
  .badge-blue { background: #dbeafe; border-color: #2563eb; color: #1e3a8a; }

  .wait-bar { height: 8px; background: #e5e7eb; border-radius: 999px; overflow: hidden; margin-top: 6px; }
  .wait-fill { height: 100%; background: #16a34a; }
  .wait-fill.amber { background: #d97706; }
  .wait-fill.red { background: #dc2626; }

  /* Manual Form */
  .form-tabs { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 12px; }
  .tab-btn.active { background: #111827; color: #ffffff; border-color: #111827; }
  .form-group { margin-bottom: 10px; }
  .form-group label { display: block; font-size: 14px; font-weight: 700; margin-bottom: 4px; color: var(--ink); }
  .form-group select, .form-group input, .form-group textarea {
    width: 100%;
    padding: 9px 10px;
    font-size: 15px;
    font-family: inherit;
    border: 2px solid #cbd5e1;
    border-radius: 8px;
    background: #ffffff;
    color: var(--ink);
  }
  .topics-grid { display: flex; flex-wrap: wrap; gap: 8px; }
  .topic-chk {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 5px 9px;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    background: #f8fafc;
    font-size: 13px;
    font-weight: 600;
  }

  .empty-state {
    text-align: center;
    padding: 20px 12px;
    color: var(--muted);
    background: #f8fafc;
    border: 2px dashed #cbd5e1;
    border-radius: 10px;
    font-weight: 600;
  }

  /* Confirmation Modal */
  .modal-backdrop {
    position: fixed;
    inset: 0;
    background: rgba(15, 23, 42, 0.6);
    display: none;
    align-items: center;
    justify-content: center;
    padding: 16px;
    z-index: 999;
  }
  .modal {
    background: #ffffff;
    border-radius: 14px;
    max-width: 460px;
    width: 100%;
    padding: 20px;
    border: 3px solid #0f172a;
    box-shadow: 0 20px 40px rgba(0, 0, 0, 0.25);
  }
  .modal h3 { margin: 0 0 8px; font-size: 20px; }
  .modal p { margin: 0 0 16px; font-size: 16px; color: var(--muted); }
  .modal-actions { display: flex; justify-content: flex-end; gap: 10px; }
</style>
</head>
<body>
<div class="wrap">
  <!-- TOP BAR -->
  <header class="topbar">
    <div class="brand">
      <h1 data-i18n="title">Azzurro Hotel Helper</h1>
      <div class="sub" data-i18n="subtitle">Automatic Reception &amp; Housekeeping Board</div>
    </div>

    <div class="clock-box">
      <div class="clock-row">
        <span data-i18n="hotel_time_label" style="font-weight:700;">Hotel Clock (06:00 – 22:00)</span>
        <span class="clock-big" id="hotelClock">Loading...</span>
      </div>
      <div class="progress-track"><div class="progress-fill" id="dayProgress" style="width:0%"></div></div>
    </div>

    <div class="top-actions">
      <span class="pill pill-wait" id="botStatusPill">⏳ Loading...</span>
      <span class="pill pill-ok" id="healthPill">● Checking...</span>
      <button class="soft" id="pauseBtn" onclick="askTogglePause()">⏸ Pause Bot</button>
      <button class="soft" id="langBtn" onclick="toggleLang()">हिंदी</button>
    </div>
  </header>

  <!-- DEMO MODE BAR -->
  <div class="demo-bar" id="demoBar">
    <div>
      <strong>🎬 <span data-i18n="demo_banner">OFFLINE DEMO MODE — Simulated Practice Hotel</span></strong>
      <span id="demoScoreText" style="margin-left:10px;font-weight:700;"></span>
    </div>
    <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;">
      <button onclick="demoControl('toggle_clock')" id="demoClockBtn">⏸ Pause Clock</button>
      <button onclick="demoControl('speed', 0.5)">0.5x</button>
      <button onclick="demoControl('speed', 1.0)">1x</button>
      <button onclick="demoControl('speed', 2.0)">2x</button>
      <button class="danger" onclick="demoControl('restart')">↻ Restart Demo</button>
    </div>
  </div>

  <!-- CONNECTION ERROR BANNER -->
  <div class="conn-error" id="connErrorBanner">
    ⚠ Cannot reach the local bot server right now. Retrying automatically...
  </div>

  <!-- BIG NEEDS ATTENTION BANNER -->
  <section class="attention-banner calm" id="attentionBanner">
    <div class="att-header">
      <div class="att-title" id="attTitle">✓ No urgent hotel notice right now</div>
      <span class="badge badge-green" id="attDeadlineBadge">All clear</span>
    </div>
    <div id="attBody" style="font-size:15px;">The bot will alert you here immediately if an unexpected mid-day hotel notice arrives.</div>
    <div class="att-grid" id="attDetails" style="display:none;"></div>
  </section>

  <!-- LIVE SCORE-SAFETY CHECKLIST -->
  <section class="card">
    <div class="card-head">
      <h2 data-i18n="checklist_title">✓ Live Hotel Rules Checklist</h2>
      <span class="hint" data-i18n="checklist_hint">Green ticks mean every score rule is currently safe</span>
    </div>
    <div class="checklist" id="checklistGrid">
      <div class="empty-state">Loading hotel rules check...</div>
    </div>
  </section>

  <div class="main-grid">
    <!-- LEFT COLUMN -->
    <div>
      <!-- 4x5 ROOM MAP -->
      <section class="card">
        <div class="card-head">
          <h2 data-i18n="room_map_title">🏨 20-Room Hotel Map (Floor 4 down to Floor 1)</h2>
          <span class="hint" data-i18n="room_map_hint">♿ Floor 1 rooms have step-free access</span>
        </div>
        <div id="roomsMap">
          <div class="empty-state">Loading rooms...</div>
        </div>
      </section>

      <!-- ARRIVALS PANEL -->
      <section class="card">
        <div class="card-head">
          <h2 data-i18n="arrivals_title">🧳 Guest Arrivals &amp; Waiting Timer</h2>
          <span class="hint" data-i18n="arrivals_hint">Waiting guests leave if not given a clean room within 30 minutes</span>
        </div>
        <div class="scroll-panel" id="arrivalsPanel">
          <div class="empty-state">Loading guest arrivals...</div>
        </div>
      </section>

      <!-- ACTIVITY LOG -->
      <section class="card">
        <div class="card-head">
          <h2 data-i18n="activity_title">📝 Activity Log (What the Bot Did &amp; Why)</h2>
          <span class="hint" data-i18n="activity_hint">Newest actions appear at the top</span>
        </div>
        <div class="scroll-panel" id="activityPanel">
          <div class="empty-state">No actions taken yet.</div>
        </div>
      </section>
    </div>

    <!-- RIGHT COLUMN -->
    <div>
      <!-- STAFF PANEL -->
      <section class="card">
        <div class="card-head">
          <h2 data-i18n="staff_title">🧹 Cleaning &amp; Repair Staff</h2>
          <span class="hint" data-i18n="staff_hint">2 cleaners (30m each) • 1 repair person (45m each)</span>
        </div>
        <div id="staffPanel">
          <div class="empty-state">Loading staff schedule...</div>
        </div>
      </section>

      <!-- MESSAGES PANEL -->
      <section class="card">
        <div class="card-head">
          <h2 data-i18n="messages_title">💬 Guest Messages &amp; Replies</h2>
          <span class="hint" data-i18n="messages_hint">Safety replies within 30 min • Other replies within 2 hours</span>
        </div>
        <div class="scroll-panel" id="messagesPanel">
          <div class="empty-state">No guest messages received yet.</div>
        </div>
      </section>

      <!-- MANUAL CONTROL PANEL -->
      <section class="card">
        <div class="card-head">
          <h2 data-i18n="manual_title">✋ Handle by Hand (Manual Controls)</h2>
          <span class="hint" data-i18n="manual_hint">Always asks you to confirm before sending</span>
        </div>
        <div class="form-tabs">
          <button class="tab-btn active" onclick="setTab('assign')" id="tab_assign">🛏 Assign Room</button>
          <button class="tab-btn" onclick="setTab('clean')" id="tab_clean">🧹 Clean Room</button>
          <button class="tab-btn" onclick="setTab('repair')" id="tab_repair">🔧 Repair Room</button>
          <button class="tab-btn" onclick="setTab('reply')" id="tab_reply">💬 Reply to Guest</button>
        </div>

        <div id="form_assign">
          <div class="form-group">
            <label>Select Guest / Booking</label>
            <select id="selAssignBooking"></select>
          </div>
          <div class="form-group">
            <label>Select Room</label>
            <select id="selAssignRoom"></select>
          </div>
          <button class="primary" onclick="confirmManual('assign')">Review &amp; Assign Room</button>
        </div>

        <div id="form_clean" style="display:none;">
          <div class="form-group">
            <label>Room to Clean</label>
            <select id="selCleanRoom"></select>
          </div>
          <button class="primary" onclick="confirmManual('clean')">Review &amp; Send Cleaner</button>
        </div>

        <div id="form_repair" style="display:none;">
          <div class="form-group">
            <label>Room to Repair</label>
            <select id="selRepairRoom"></select>
          </div>
          <button class="primary" onclick="confirmManual('repair')">Review &amp; Send Repair Person</button>
        </div>

        <div id="form_reply" style="display:none;">
          <div class="form-group">
            <label>Select Unanswered Message</label>
            <select id="selReplyMessage"></select>
          </div>
          <div class="form-group">
            <label>Message Text (Never promise money back)</label>
            <textarea id="txtReplyBody" rows="3" placeholder="Write a polite reply..."></textarea>
          </div>
          <div class="form-group">
            <label>Topics</label>
            <div class="topics-grid" id="replyTopicsGrid"></div>
          </div>
          <div class="form-group">
            <label style="display:flex;align-items:center;gap:8px;cursor:pointer;">
              <input type="checkbox" id="chkEscalate" style="width:auto;" />
              <span>Manager needed (only for refund requests or safety risks)</span>
            </label>
          </div>
          <button class="primary" onclick="confirmManual('reply')">Review &amp; Send Reply</button>
        </div>

        <div style="margin-top:14px;padding-top:12px;border-top:1px solid var(--border);display:flex;gap:8px;flex-wrap:wrap;">
          <input id="blockInput" placeholder="Block room/floor (e.g. 304 or F3)" style="flex:1;min-width:170px;padding:8px;border:2px solid #cbd5e1;border-radius:8px;font-size:14px;" />
          <button class="danger" onclick="askBlockTarget()">⛔ Block &amp; Vacate</button>
          <button onclick="askClearBlocks()">↺ Clear Notice Blocks</button>
        </div>
        <div id="manualFeedback" style="margin-top:10px;font-weight:700;"></div>
      </section>
    </div>
  </div>
</div>

<!-- CONFIRMATION MODAL -->
<div class="modal-backdrop" id="confirmModal">
  <div class="modal">
    <h3 id="modalTitle">Confirm Action</h3>
    <p id="modalDesc">Are you sure?</p>
    <div class="modal-actions">
      <button onclick="closeModal()">Cancel</button>
      <button class="primary" id="modalConfirmBtn">Yes, Confirm</button>
    </div>
  </div>
</div>

<script>
const I18N = {
  en: {
    title: "Azzurro Hotel Helper",
    subtitle: "Automatic Reception & Housekeeping Board",
    hotel_time_label: "Hotel Clock (06:00 – 22:00)",
    checklist_title: "✓ Live Hotel Rules Checklist",
    checklist_hint: "Green ticks mean every score rule is currently safe",
    room_map_title: "🏨 20-Room Hotel Map (Floor 4 down to Floor 1)",
    room_map_hint: "♿ Floor 1 rooms have step-free access",
    arrivals_title: "🧳 Guest Arrivals & Waiting Timer",
    arrivals_hint: "Waiting guests leave if not given a clean room within 30 minutes",
    activity_title: "📝 Activity Log (What the Bot Did & Why)",
    activity_hint: "Newest actions appear at the top",
    staff_title: "🧹 Cleaning & Repair Staff",
    staff_hint: "2 cleaners (30m each) • 1 repair person (45m each)",
    messages_title: "💬 Guest Messages & Replies",
    messages_hint: "Safety replies within 30 min • Other replies within 2 hours",
    manual_title: "✋ Handle by Hand (Manual Controls)",
    manual_hint: "Always asks you to confirm before sending",
    demo_banner: "OFFLINE DEMO MODE — Simulated Practice Hotel",
    bot_running: "▶ Bot is running",
    bot_paused: "⏸ Bot is paused",
    bot_waiting: "⏳ Waiting for day to start",
    bot_finished: "🏁 Day finished",
    statuses: {
      ready: ["✓", "Free and ready"],
      occupied: ["🛏", "Guest staying"],
      reserved: ["📅", "Reserved for an arriving guest"],
      needs_cleaning: ["🧹", "Needs cleaning"],
      being_cleaned: ["✨", "Being cleaned"],
      under_repair: ["🔧", "Under repair"],
      unavailable: ["⛔", "Unavailable (notice)"]
    }
  },
  hi: {
    title: "अज़ूरो होटल सहायक",
    subtitle: "ऑटोमैटिक रिसेप्शन और सफ़ाई बोर्ड",
    hotel_time_label: "होटल घड़ी (06:00 – 22:00)",
    checklist_title: "✓ होटल नियमों की लाइव जाँच",
    checklist_hint: "हरा निशान मतलब सभी नियम सुरक्षित हैं",
    room_map_title: "🏨 20 कमरों का नक्शा (मंज़िल 4 से मंज़िल 1)",
    room_map_hint: "♿ मंज़िल 1 के कमरे बिना सीढ़ी (स्टेप-फ्री) हैं",
    arrivals_title: "🧳 मेहमानों का आगमन और प्रतीक्षा समय",
    arrivals_hint: "30 मिनट में कमरा न मिलने पर मेहमान जा सकता है",
    activity_title: "📝 काम का रिकॉर्ड (बॉट ने क्या किया और क्यों)",
    activity_hint: "सबसे नया काम सबसे ऊपर दिखता है",
    staff_title: "🧹 सफ़ाई और मरम्मत स्टाफ़",
    staff_hint: "2 सफ़ाईकर्मी (30 मिनट) • 1 मिस्त्री (45 मिनट)",
    messages_title: "💬 मेहमानों के संदेश और जवाब",
    messages_hint: "सुरक्षा संदेश: 30 मिनट • अन्य संदेश: 2 घंटे",
    manual_title: "✋ खुद संभालें (मैनुअल कंट्रोल)",
    manual_hint: "हर काम से पहले आपसे पुष्टि पूछेगा",
    demo_banner: "ऑफ़लाइन डेमो मोड — नकली अभ्यास होटल",
    bot_running: "▶ बॉट चल रहा है",
    bot_paused: "⏸ बॉट रुका हुआ है",
    bot_waiting: "⏳ दिन शुरू होने का इंतज़ार",
    bot_finished: "🏁 दिन समाप्त हुआ",
    statuses: {
      ready: ["✓", "खाली और तैयार"],
      occupied: ["🛏", "मेहमान रुके हैं"],
      reserved: ["📅", "आने वाले मेहमान के लिए आरक्षित"],
      needs_cleaning: ["🧹", "सफ़ाई ज़रूरी"],
      being_cleaned: ["✨", "सफ़ाई चल रही है"],
      under_repair: ["🔧", "मरम्मत चल रही है"],
      unavailable: ["⛔", "बंद (नोटिस के कारण)"]
    }
  }
};

const TOPICS_LIST = [
  ["room_problem", "Room problem"],
  ["noise", "Noise"],
  ["late_arrival", "Late arrival"],
  ["early_checkin", "Early check-in"],
  ["refund", "Refund request"],
  ["lost_property", "Lost item"],
  ["safety", "Safety / injury risk"],
  ["question", "Question"]
];

let currentLang = "en";
let latestState = null;
let pendingModalAction = null;

function esc(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function initManualTopics() {
  const grid = document.getElementById("replyTopicsGrid");
  grid.innerHTML = TOPICS_LIST.map(([val, lbl]) =>
    `<label class="topic-chk"><input type="checkbox" value="${val}" /> ${esc(lbl)}</label>`
  ).join("");
}

function toggleLang() {
  currentLang = currentLang === "en" ? "hi" : "en";
  document.getElementById("langBtn").textContent = currentLang === "en" ? "हिंदी" : "English";
  applyI18n();
  if (latestState) renderState(latestState);
}

function applyI18n() {
  const t = I18N[currentLang];
  document.querySelectorAll("[data-i18n]").forEach(el => {
    const k = el.getAttribute("data-i18n");
    if (t[k]) el.textContent = t[k];
  });
}

function setTab(tab) {
  for (const name of ["assign", "clean", "repair", "reply"]) {
    document.getElementById("form_" + name).style.display = name === tab ? "block" : "none";
    document.getElementById("tab_" + name).classList.toggle("active", name === tab);
  }
}

async function refresh() {
  try {
    const res = await fetch("/api/state");
    if (!res.ok) throw new Error("Server returned " + res.status);
    const data = await res.json();
    latestState = data;
    document.getElementById("connErrorBanner").style.display = "none";
    renderState(data);
  } catch (err) {
    document.getElementById("connErrorBanner").style.display = "block";
  }
}

function renderState(d) {
  const t = I18N[currentLang];

  // Top bar clock & progress
  document.getElementById("hotelClock").textContent =
    d.bot_status === "waiting" ? "06:00 (Wait)" : (d.hotel_time || "--:--");
  document.getElementById("dayProgress").style.width = `${d.day_progress_pct || 0}%`;

  const botPill = document.getElementById("botStatusPill");
  const pauseBtn = document.getElementById("pauseBtn");
  if (d.bot_status === "running") {
    botPill.className = "pill pill-ok";
    botPill.textContent = t.bot_running;
    pauseBtn.textContent = "⏸ Pause Bot";
  } else if (d.bot_status === "paused") {
    botPill.className = "pill pill-warn";
    botPill.textContent = t.bot_paused;
    pauseBtn.textContent = "▶ Resume Bot";
  } else if (d.bot_status === "finished") {
    botPill.className = "pill pill-wait";
    botPill.textContent = t.bot_finished;
    pauseBtn.textContent = "⏸ Pause Bot";
  } else {
    botPill.className = "pill pill-wait";
    botPill.textContent = t.bot_waiting;
    pauseBtn.textContent = "⏸ Pause Bot";
  }

  const healthPill = document.getElementById("healthPill");
  if (d.health === "healthy") {
    healthPill.className = "pill pill-ok";
    healthPill.textContent = "● Healthy";
  } else if (d.health === "warning") {
    healthPill.className = "pill pill-warn";
    healthPill.textContent = "▲ Needs Check";
  } else {
    healthPill.className = "pill pill-err";
    healthPill.textContent = "✕ Error";
  }
  healthPill.title = d.health_reason || "";

  // Demo bar
  const demoBar = document.getElementById("demoBar");
  if (d.demo && d.demo.enabled) {
    demoBar.style.display = "flex";
    document.getElementById("demoClockBtn").textContent = d.demo.clock_paused ? "▶ Resume Clock" : "⏸ Pause Clock";
    const sc = d.demo.score || {};
    document.getElementById("demoScoreText").textContent = `| Practice Score: ${sc.total ?? 100} / 100`;
  } else {
    demoBar.style.display = "none";
  }

  // Big Needs Attention Banner
  renderAttentionBanner(d);

  // Live Score-Safety Checklist
  renderChecklist(d.safety_checklist || []);

  // Room Map
  renderRooms(d.rooms || [], t);

  // Arrivals
  renderArrivals(d.bookings || []);

  // Staff
  renderStaff(d.staff || {});

  // Messages
  renderMessages(d.messages || []);

  // Activity Log
  renderActivity(d.action_log || []);

  // Populate Manual Dropdowns without resetting user selection
  syncManualDropdowns(d);
}

function renderAttentionBanner(d) {
  const banner = document.getElementById("attentionBanner");
  const title = document.getElementById("attTitle");
  const badge = document.getElementById("attDeadlineBadge");
  const body = document.getElementById("attBody");
  const details = document.getElementById("attDetails");

  const notices = (d.notices || []).filter(n => !n.expired);
  if (notices.length === 0) {
    const pastNotices = d.notices || [];
    if (d.bot_status === "waiting") {
      banner.className = "attention-banner calm";
      title.textContent = "⏳ Waiting for Hotel Day to Start";
      badge.className = "badge badge-blue";
      badge.textContent = "Connected • Ready";
      body.textContent = "Connected with your hotel API key, but no day is running yet (server says: Start a Practice Day on your interview page). Once you click Start, live rooms, bookings, events, and automatic actions appear here right away.";
      details.style.display = "none";
    } else if (pastNotices.length > 0) {
      banner.className = "attention-banner calm";
      title.textContent = "✓ Notice window ended — hotel back to normal";
      badge.className = "badge badge-green";
      badge.textContent = "Completed";
      body.textContent = pastNotices[0].text;
      details.style.display = "none";
    } else {
      banner.className = "attention-banner calm";
      title.textContent = "✓ Needs Attention: Nothing urgent right now";
      badge.className = "badge badge-green";
      badge.textContent = "All clear";
      body.textContent = "When a mid-day notice arrives from the hotel, it will appear right here with a deadline countdown.";
      details.style.display = "none";
    }
    return;
  }

  const n = notices[0];
  const hasPending = n.pending_items && n.pending_items.length > 0;
  banner.className = hasPending ? "attention-banner urgent" : "attention-banner";
  title.textContent = hasPending ? "⚠ NEEDS ATTENTION: Urgent Hotel Notice" : "✓ Notice Handled by Bot";
  if (n.minutes_left !== null && n.minutes_left !== undefined) {
    badge.className = n.minutes_left <= 30 && hasPending ? "badge badge-red" : "badge badge-amber";
    badge.textContent = n.minutes_left >= 0
      ? `⏱ ${n.minutes_left} min left (deadline ${n.deadline_time})`
      : `⚠ Deadline ${n.deadline_time} passed`;
  } else {
    badge.className = "badge badge-amber";
    badge.textContent = `Received at ${n.received_time}`;
  }
  body.innerHTML = `<div style="font-size:17px;font-weight:700;">"${esc(n.text)}"</div>`;

  const pendingHtml = hasPending
    ? `<ul style="margin:4px 0 0 18px;padding:0;">${n.pending_items.map(p => `<li>${esc(p)}</li>`).join("")}</ul>`
    : `<span style="color:#15803d;font-weight:700;">✓ All required steps are done.</span>`;

  details.style.display = "grid";
  details.innerHTML = `
    <div class="att-box">
      <strong>What the bot decided</strong>
      <div>${esc(n.what_bot_decided || "Analyzing notice...")}</div>
    </div>
    <div class="att-box">
      <strong>What is still pending</strong>
      <div>${pendingHtml}</div>
    </div>
  `;
}

function renderChecklist(items) {
  const el = document.getElementById("checklistGrid");
  if (!items.length) {
    el.innerHTML = `<div class="empty-state">Waiting for hotel data...</div>`;
    return;
  }
  el.innerHTML = items.map(item => `
    <div class="check-item ${item.ok ? "check-ok" : "check-bad"}">
      <div class="check-icon">${item.ok ? "✓" : "✕"}</div>
      <div>
        <div style="font-weight:800;font-size:15px;">${esc(item.label)}</div>
        <div style="font-size:13px;opacity:0.88;">${esc(item.detail || "")}</div>
      </div>
    </div>
  `).join("");
}

function renderRooms(rooms, t) {
  const el = document.getElementById("roomsMap");
  if (!rooms.length) {
    el.innerHTML = `<div class="empty-state">Rooms will appear here as soon as the hotel day starts.</div>`;
    return;
  }
  const byFloor = { 4: [], 3: [], 2: [], 1: [] };
  for (const r of rooms) {
    if (byFloor[r.floor]) byFloor[r.floor].push(r);
  }
  const typeNames = { single: "Single", double: "Double", family: "Family" };
  let html = "";
  for (const f of [4, 3, 2, 1]) {
    const row = (byFloor[f] || []).sort((a, b) => a.room.localeCompare(b.room));
    const sfTag = f === 1 ? `<span class="badge badge-blue">♿ Step-free Floor (No Stairs)</span>` : "";
    html += `<div class="floor-block"><div class="floor-label">Floor ${f} ${sfTag}</div><div class="floor-row">`;
    for (const r of row) {
      const st = r.status_key || "ready";
      const [icon, label] = (t.statuses && t.statuses[st]) || ["•", st];
      let sub = "";
      if (st === "occupied" && r.guest_name) sub = `Guest: ${r.guest_name}`;
      else if (st === "reserved" && r.guest_name) sub = `For: ${r.guest_name}`;
      else if (st === "being_cleaned") sub = `${r.clean_progress_min} / 30 min`;
      else if (st === "under_repair") sub = `${r.repair_progress_min} / 45 min`;
      else if (st === "needs_cleaning") sub = `Dirty ${r.dirty_minutes}m (${r.clean_sla_left}m left)`;
      else if (st === "unavailable" && r.blocked_reason) sub = r.blocked_reason;

      const tags = [];
      if (r.step_free_accessible) tags.push(`<span class="tag-mini">♿ Step-free</span>`);
      if (r.needs_repair && st !== "under_repair") tags.push(`<span class="tag-mini">🔧 Needs repair</span>`);

      html += `
        <div class="room-card st-${esc(st)}">
          <div class="room-top">
            <span class="room-num">${esc(r.room)}</span>
            <span class="room-type">${esc(typeNames[r.type] || r.type)}</span>
          </div>
          <div class="room-status-line"><span>${icon}</span><span>${esc(label)}</span></div>
          ${sub ? `<div class="room-sub">${esc(sub)}</div>` : ""}
          ${tags.length ? `<div style="display:flex;flex-wrap:wrap;gap:4px;">${tags.join("")}</div>` : ""}
        </div>
      `;
    }
    html += `</div></div>`;
  }
  el.innerHTML = html;
}

function renderArrivals(bookings) {
  const el = document.getElementById("arrivalsPanel");
  const visible = bookings.filter(b => b.status !== "cancelled");
  if (!visible.length) {
    el.innerHTML = `<div class="empty-state">No guest bookings loaded yet.</div>`;
    return;
  }
  const statusMap = {
    waiting: ["⏳", "Waiting for room", "badge-red"],
    confirmed: ["📅", "Arriving later", "badge-blue"],
    staying: ["🛏", "Staying in room", "badge-green"],
    checked_out: ["✓", "Checked out", ""],
  };
  el.innerHTML = visible.map(b => {
    const [ic, lbl, cls] = statusMap[b.status] || ["•", b.status, ""];
    const isWaiting = b.status === "waiting";
    const pct = isWaiting ? Math.min(100, Math.round((b.waited_minutes / 30) * 100)) : 0;
    const fillCls = b.waited_minutes >= 22 ? "red" : (b.waited_minutes >= 12 ? "amber" : "");
    const timeNote = b.status === "staying"
      ? `Check-out ${b.checkout_due || "-"}`
      : `Arrival ${b.arrival_time || "-"}`;

    return `
      <div class="item-row ${isWaiting && b.waited_minutes >= 20 ? "urgent" : (isWaiting ? "warn" : "")}">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
          <div>
            <strong style="font-size:16px;">${esc(b.guest || b.booking_id)}</strong>
            <span class="badge">${esc(b.effective_room_type || b.room_type)}</span>
            ${b.step_free ? `<span class="badge badge-blue">♿ Step-free</span>` : ""}
          </div>
          <div>
            <span class="badge ${cls}">${ic} ${esc(lbl)}</span>
            <span class="badge">Room: <strong>${esc(b.room || "Not assigned")}</strong></span>
          </div>
        </div>
        <div style="font-size:14px;color:var(--muted);margin-top:4px;">
          ${esc(timeNote)} • Need: ${esc(b.requirements_summary || "Standard room")}
        </div>
        ${isWaiting ? `
          <div style="margin-top:6px;font-size:14px;font-weight:700;color:${b.waited_minutes >= 22 ? "#b91c1c" : "#92400e"};">
            ⏱ Waiting for room: ${b.waited_minutes} / 30 min (${Math.max(0, b.minutes_until_leave)} min left before guest leaves)
          </div>
          <div class="wait-bar"><div class="wait-fill ${fillCls}" style="width:${pct}%"></div></div>
        ` : ""}
      </div>
    `;
  }).join("");
}

function renderStaff(staff) {
  const el = document.getElementById("staffPanel");
  const cleaners = staff.active_cleaners || [];
  const maxC = staff.max_cleaners ?? 2;
  const cleanQ = staff.clean_queue || [];
  const repQ = staff.repair_queue || [];

  let html = "";
  for (let i = 0; i < 2; i++) {
    const c = cleaners[i];
    if (i >= maxC && !c) {
      html += `<div class="lane"><div class="lane-head"><span>🧹 Cleaner ${i + 1}</span><span class="badge badge-amber">Unavailable (Notice)</span></div></div>`;
    } else if (c) {
      const pct = Math.min(100, Math.round((c.elapsed_min / 30) * 100));
      html += `
        <div class="lane">
          <div class="lane-head">
            <span>🧹 Cleaner ${i + 1} — Cleaning Room ${esc(c.room)}</span>
            <span>${c.elapsed_min} / 30 min (${c.remaining_min}m left)</span>
          </div>
          <div class="lane-bar"><div class="lane-fill" style="width:${pct}%"></div></div>
        </div>
      `;
    } else {
      html += `<div class="lane"><div class="lane-head"><span>🧹 Cleaner ${i + 1}</span><span class="badge badge-green">✓ Ready for next room</span></div></div>`;
    }
  }

  if (staff.active_repair) {
    const rp = staff.active_repair;
    const pct = Math.min(100, Math.round((rp.elapsed_min / 45) * 100));
    html += `
      <div class="lane">
        <div class="lane-head">
          <span>🔧 Repair Person — Fixing Room ${esc(rp.room)}</span>
          <span>${rp.elapsed_min} / 45 min (${rp.remaining_min}m left)</span>
        </div>
        <div style="font-size:13px;color:var(--muted);margin-bottom:5px;">${esc(rp.reason)}</div>
        <div class="lane-bar"><div class="lane-fill rep" style="width:${pct}%"></div></div>
      </div>
    `;
  } else if (staff.repair_available === false) {
    html += `<div class="lane"><div class="lane-head"><span>🔧 Repair Person</span><span class="badge badge-amber">Unavailable (Notice)</span></div></div>`;
  } else {
    html += `<div class="lane"><div class="lane-head"><span>🔧 Repair Person</span><span class="badge badge-green">✓ Ready for repair jobs</span></div></div>`;
  }

  html += `<div style="margin-top:10px;font-size:14px;">`;
  html += `<strong>Waiting for cleaning (${cleanQ.length}):</strong> `;
  html += cleanQ.length
    ? cleanQ.map(q => `<span class="badge ${q.time_left <= 60 ? "badge-red" : "badge-amber"}">Room ${esc(q.room)} (${q.time_left}m left)</span>`).join(" ")
    : `<span style="color:var(--muted);">None</span>`;
  html += `<br/><strong style="display:inline-block;margin-top:6px;">Waiting for repair (${repQ.length}):</strong> `;
  html += repQ.length
    ? repQ.map(q => `<span class="badge badge-red">${q.safety ? "⚠ " : ""}Room ${esc(q.room)} (${q.time_left}m left)</span>`).join(" ")
    : `<span style="color:var(--muted);">None</span>`;
  html += `</div>`;
  el.innerHTML = html;
}

function renderMessages(messages) {
  const el = document.getElementById("messagesPanel");
  if (!messages.length) {
    el.innerHTML = `<div class="empty-state">No guest messages received yet.</div>`;
    return;
  }
  el.innerHTML = messages.map(m => {
    const topics = (m.topic_labels || []).map(lbl => `<span class="badge badge-blue">${esc(lbl)}</span>`).join(" ");
    const mgr = m.analysis?.escalate ? `<span class="badge badge-red">⚠ Manager needed</span>` : "";
    let timerBadge = "";
    if (m.replied) {
      timerBadge = `<span class="badge badge-green">✓ Answered</span>`;
    } else {
      const left = m.time_left_minutes;
      const cls = left <= 15 ? "badge-red" : "badge-amber";
      timerBadge = `<span class="badge ${cls}">⏱ ${left >= 0 ? left + "m left to answer" : "Overdue!"}</span>`;
    }
    return `
      <div class="item-row ${!m.replied && m.is_safety ? "urgent" : ""}">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;">
          <div>
            <strong>${esc(m.guest_name)}</strong>
            ${m.room ? `<span class="badge">Room ${esc(m.room)}</span>` : ""}
            <span style="font-size:13px;color:var(--muted);">at ${esc(m.received_time)}</span>
          </div>
          <div style="display:flex;gap:6px;flex-wrap:wrap;">${timerBadge} ${mgr}</div>
        </div>
        <div style="margin:6px 0;font-size:15px;">"${esc(m.text)}"</div>
        <div style="display:flex;gap:5px;flex-wrap:wrap;margin-bottom:6px;">${topics}</div>
        <div style="font-size:14px;color:#14532d;background:#f0fdf4;padding:6px 9px;border-radius:8px;border:1px solid #bbf7d0;">
          <strong>Reply sent:</strong> ${esc(m.reply_payload?.text || (m.replied ? "Sent" : "Preparing reply..."))}
        </div>
      </div>
    `;
  }).join("");
}

function renderActivity(logs) {
  const el = document.getElementById("activityPanel");
  if (!logs.length) {
    el.innerHTML = `<div class="empty-state">Waiting for the bot's first action...</div>`;
    return;
  }
  el.innerHTML = logs.map(a => `
    <div class="item-row ${a.success ? "" : "urgent"}" style="margin-bottom:8px;padding:9px 12px;">
      <span class="badge" style="margin-right:6px;">${esc(a.hotel_time)}</span>
      <span style="font-weight:700;">${a.success ? "✓" : "✕"} ${esc(a.summary || a.action)}</span>
    </div>
  `).join("");
}

function syncManualDropdowns(d) {
  const fillSelect = (id, opts, placeholder) => {
    const sel = document.getElementById(id);
    const prev = sel.value;
    const html = [`<option value="">${esc(placeholder)}</option>`]
      .concat(opts.map(o => `<option value="${esc(o.v)}">${esc(o.l)}</option>`))
      .join("");
    if (sel.dataset.lastHtml !== html) {
      sel.innerHTML = html;
      sel.dataset.lastHtml = html;
      if (prev) sel.value = prev;
    }
  };

  const bookings = (d.bookings || []).filter(b => b.status !== "cancelled" && b.status !== "checked_out");
  fillSelect(
    "selAssignBooking",
    bookings.map(b => ({ v: b.booking_id, l: `${b.guest || b.booking_id} (${b.room_type}${b.step_free ? ", step-free" : ""}, now: ${b.room || "none"})` })),
    "Choose guest..."
  );

  const rooms = (d.rooms || []).slice().sort((a, b) => a.room.localeCompare(b.room));
  fillSelect(
    "selAssignRoom",
    rooms.map(r => ({ v: r.room, l: `Room ${r.room} (${r.type}, Floor ${r.floor}) — ${r.status_key.replace("_", " ")}` })),
    "Choose room..."
  );
  fillSelect(
    "selCleanRoom",
    rooms.filter(r => !r.occupied_by).map(r => ({ v: r.room, l: `Room ${r.room} (${r.clean ? "clean" : "dirty"})` })),
    "Choose room to clean..."
  );
  fillSelect(
    "selRepairRoom",
    rooms.map(r => ({ v: r.room, l: `Room ${r.room}${r.needs_repair ? " (Needs repair)" : ""}` })),
    "Choose room to repair..."
  );
  const unanswered = (d.messages || []).filter(m => !m.replied);
  fillSelect(
    "selReplyMessage",
    unanswered.map(m => ({ v: m.message_id, l: `${m.guest_name}: ${m.text.slice(0, 45)}` })),
    unanswered.length ? "Choose message..." : "All messages answered!"
  );
}

function showModal(title, desc, fn) {
  document.getElementById("modalTitle").textContent = title;
  document.getElementById("modalDesc").textContent = desc;
  pendingModalAction = fn;
  document.getElementById("confirmModal").style.display = "flex";
}

function closeModal() {
  document.getElementById("confirmModal").style.display = "none";
  pendingModalAction = null;
}

document.getElementById("modalConfirmBtn").onclick = async () => {
  const fn = pendingModalAction;
  closeModal();
  if (fn) await fn();
};

function setFeedback(ok, msg) {
  const fb = document.getElementById("manualFeedback");
  fb.style.color = ok ? "#15803d" : "#b91c1c";
  fb.textContent = (ok ? "✓ " : "✕ ") + msg;
}

async function postJson(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body)
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || "Action failed");
  }
  await refresh();
  return data;
}

function confirmManual(kind) {
  if (kind === "assign") {
    const bid = document.getElementById("selAssignBooking").value;
    const room = document.getElementById("selAssignRoom").value;
    if (!bid || !room) return setFeedback(false, "Please choose both a guest and a room.");
    showModal("Confirm Room Assignment", `Give Room ${room} to booking ${bid}?`, async () => {
      try {
        await postJson("/api/command", { action: "assign", booking_id: bid, room });
        setFeedback(true, `Assigned Room ${room} to ${bid}.`);
      } catch (e) { setFeedback(false, e.message); }
    });
  } else if (kind === "clean") {
    const room = document.getElementById("selCleanRoom").value;
    if (!room) return setFeedback(false, "Please choose a room to clean.");
    showModal("Confirm Cleaning", `Send a cleaner into Room ${room}?`, async () => {
      try {
        await postJson("/api/command", { action: "clean", room });
        setFeedback(true, `Sent cleaner to Room ${room}.`);
      } catch (e) { setFeedback(false, e.message); }
    });
  } else if (kind === "repair") {
    const room = document.getElementById("selRepairRoom").value;
    if (!room) return setFeedback(false, "Please choose a room to repair.");
    showModal("Confirm Repair", `Send the repair person to Room ${room}?`, async () => {
      try {
        await postJson("/api/command", { action: "repair", room });
        setFeedback(true, `Sent repair person to Room ${room}.`);
      } catch (e) { setFeedback(false, e.message); }
    });
  } else if (kind === "reply") {
    const mid = document.getElementById("selReplyMessage").value;
    const text = document.getElementById("txtReplyBody").value.trim();
    const topics = Array.from(document.querySelectorAll("#replyTopicsGrid input:checked")).map(x => x.value);
    const escalate = document.getElementById("chkEscalate").checked;
    if (!mid || !text) return setFeedback(false, "Choose an unanswered message and enter your reply.");
    if (!topics.length) topics.push("question");
    showModal("Confirm Guest Reply (Can only send once!)", `Send this reply to ${mid}? "${text}"`, async () => {
      try {
        await postJson("/api/command", { action: "reply", message_id: mid, text, topics, escalate });
        document.getElementById("txtReplyBody").value = "";
        setFeedback(true, `Sent reply to ${mid}.`);
      } catch (e) { setFeedback(false, e.message); }
    });
  }
}

function askTogglePause() {
  const isPaused = Boolean(latestState?.constraints?.paused);
  showModal(
    isPaused ? "Resume Automatic Bot?" : "Pause Automatic Bot?",
    isPaused ? "The bot will start making automatic room, cleaning, and reply decisions again." : "The bot will stop taking automatic actions until you resume it.",
    async () => {
      await postJson("/api/override", { paused: !isPaused });
      setFeedback(true, isPaused ? "Bot resumed." : "Bot paused.");
    }
  );
}

function askBlockTarget() {
  const v = document.getElementById("blockInput").value.trim().toUpperCase();
  if (!v) return setFeedback(false, "Enter a room number (e.g. 304) or floor (e.g. F3).");
  showModal("Confirm Block & Vacate", `Block ${v} and move any staying guests out?`, async () => {
    try {
      if (v.startsWith("F") && v.length === 2) {
        await postJson("/api/override", { add_vacate_floor: parseInt(v[1], 10) });
      } else {
        await postJson("/api/override", { add_vacate_room: v });
      }
      document.getElementById("blockInput").value = "";
      setFeedback(true, `Blocked ${v}.`);
    } catch (e) { setFeedback(false, e.message); }
  });
}

function askClearBlocks() {
  showModal("Clear Manual Notice Blocks?", "Allow blocked floors and rooms to be used again?", async () => {
    await postJson("/api/override", { clear_constraints: true });
    setFeedback(true, "Cleared all manual notice blocks.");
  });
}

async function demoControl(cmd, speedVal) {
  const body = { action: cmd };
  if (speedVal !== undefined) body.speed = speedVal;
  await postJson("/api/demo", body);
}

initManualTopics();
refresh();
setInterval(refresh, 1200);
</script>
</body>
</html>
"""


class CommandRequest(BaseModel):
    action: str
    booking_id: str | None = None
    room: str | None = None
    message_id: str | None = None
    text: str | None = None
    topics: list[str] | None = None
    escalate: bool | None = None


class OverrideRequest(BaseModel):
    paused: bool | None = None
    clear_constraints: bool | None = None
    add_vacate_floor: int | None = None
    add_vacate_room: str | None = None
    max_cleaners: int | None = None


class DemoControlRequest(BaseModel):
    action: str
    speed: float | None = None


def create_dashboard_app(engine: HotelEngine, demo_controller: DemoController | None = None) -> FastAPI:
    app = FastAPI(title="Azzurro Hotel Helper Console")

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return DASHBOARD_HTML

    @app.get("/api/state")
    async def get_state() -> dict[str, Any]:
        payload = engine.state.to_dashboard_dict()
        if demo_controller is not None:
            payload["demo"] = demo_controller.status_dict()
        return payload

    @app.post("/api/command")
    async def run_command(req: CommandRequest) -> dict[str, Any]:
        cmd = req.model_dump(exclude_none=True)
        try:
            await engine._execute_manual_command(cmd, raise_on_error=True)
            return {"ok": True}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/override")
    async def apply_override(req: OverrideRequest) -> dict[str, Any]:
        c = engine.state.constraints
        if req.paused is not None:
            c.paused = req.paused
        if req.clear_constraints:
            c.blocked_floors.clear()
            c.blocked_rooms.clear()
            c.vacate_floors.clear()
            c.vacate_rooms.clear()
            c.quiet_avoid_floors.clear()
            c.quiet_avoid_rooms.clear()
            c.max_allowed_floor = None
            c.min_allowed_floor = None
            c.max_cleaners = 2
            c.repair_available = True
            c.clean_paused_until = None
            c.repair_paused_until = None
            for rm in engine.state.rooms.values():
                rm.blocked_by_notice = False
                rm.blocked_reason = None
        if req.add_vacate_floor is not None and 1 <= req.add_vacate_floor <= 4:
            c.vacate_floors.add(req.add_vacate_floor)
            c.blocked_floors.add(req.add_vacate_floor)
            for rm in engine.state.rooms.values():
                if rm.floor == req.add_vacate_floor:
                    rm.blocked_by_notice = True
                    rm.blocked_reason = "Manually closed by staff"
        if req.add_vacate_room:
            c.vacate_rooms.add(req.add_vacate_room)
            c.blocked_rooms.add(req.add_vacate_room)
            if req.add_vacate_room in engine.state.rooms:
                engine.state.rooms[req.add_vacate_room].blocked_by_notice = True
                engine.state.rooms[req.add_vacate_room].blocked_reason = "Manually closed by staff"
        if req.max_cleaners is not None:
            c.max_cleaners = max(0, req.max_cleaners)
        engine.state.save_snapshot()
        return {"ok": True}

    @app.post("/api/demo")
    async def control_demo(req: DemoControlRequest) -> dict[str, Any]:
        if demo_controller is None:
            raise HTTPException(status_code=400, detail="Demo controls are only active in demo mode.")
        if req.action == "toggle_clock":
            demo_controller.clock_paused = not demo_controller.clock_paused
        elif req.action == "speed" and req.speed is not None:
            demo_controller.speed = max(0.25, min(5.0, float(req.speed)))
        elif req.action == "restart":
            await demo_controller.restart()
        return {"ok": True, "demo": demo_controller.status_dict()}

    return app
