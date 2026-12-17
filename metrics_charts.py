"""Generate clean, mobile-friendly PNG charts for weekly social media & ads reports."""

from __future__ import annotations

import io
from typing import Any

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch

_BG_COLOR = "#F8FAF8"
_CARD_BG = "#FFFFFF"
_CARD_BORDER = "#D8E4D8"
_BRAND_DARK = "#1B4332"
_BRAND_PRIMARY = "#2D6A4F"
_BRAND_LIGHT = "#52B788"
_ACCENT_AMBER = "#E09F3E"
_ACCENT_BLUE = "#3A86FF"
_ACCENT_CORAL = "#E76F51"
_TEXT_DARK = "#1F2933"
_TEXT_MUTED = "#52606D"
_GRID_COLOR = "#E4ECE4"


def _fig_to_png_bytes(fig: Figure) -> bytes:
    canvas = FigureCanvasAgg(fig)
    buf = io.BytesIO()
    canvas.print_png(buf)
    return buf.getvalue()


def _safe_int(value: Any) -> int:
    try:
        return int(float(value or 0))
    except (TypeError, ValueError):
        return 0


def _safe_float(value: Any) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _fmt_num(val: int | float) -> str:
    if isinstance(val, float) and not val.is_integer():
        return f"{val:,.2f}"
    return f"{int(val):,}"


def _short_label(text: str, max_len: int = 28) -> str:
    clean = " ".join((text or "").split()).strip()
    if len(clean) <= max_len:
        return clean or "Publicación"
    return clean[: max_len - 1].rstrip() + "…"


def _render_ig_overview_chart(
    period_label: str,
    ig_metrics: dict[str, Any],
) -> bytes:
    profile = ig_metrics.get("profile") if isinstance(ig_metrics.get("profile"), dict) else {}
    acc = ig_metrics.get("account_insights") if isinstance(ig_metrics.get("account_insights"), dict) else {}
    daily_reach = ig_metrics.get("daily_reach") if isinstance(ig_metrics.get("daily_reach"), list) else []
    posts = ig_metrics.get("posts") if isinstance(ig_metrics.get("posts"), list) else []

    username = str(profile.get("username") or "nelhealthcoach").lstrip("@")
    followers = _safe_int(profile.get("followers_count"))

    total_likes = sum(_safe_int(p.get("likes")) for p in posts if isinstance(p, dict))
    total_comments = sum(_safe_int(p.get("comments")) for p in posts if isinstance(p, dict))
    total_saved = sum(_safe_int((p.get("insights") or {}).get("saved")) for p in posts if isinstance(p, dict))
    total_shares = sum(_safe_int((p.get("insights") or {}).get("shares")) for p in posts if isinstance(p, dict))
    posts_reach = sum(_safe_int((p.get("insights") or {}).get("reach")) for p in posts if isinstance(p, dict))
    posts_views = sum(_safe_int((p.get("insights") or {}).get("views")) for p in posts if isinstance(p, dict))
    posts_interactions = sum(
        _safe_int((p.get("insights") or {}).get("total_interactions")) for p in posts if isinstance(p, dict)
    )

    reach_kpi = _safe_int(acc.get("reach")) or posts_reach
    views_kpi = _safe_int(acc.get("views")) or posts_views
    engaged_kpi = _safe_int(acc.get("accounts_engaged"))
    interactions_kpi = _safe_int(acc.get("total_interactions")) or posts_interactions or (
        total_likes + total_comments + total_saved + total_shares
    )
    profile_views_kpi = _safe_int(acc.get("profile_views"))

    fig = Figure(figsize=(11, 6.2), dpi=180, facecolor=_BG_COLOR)
    gs = fig.add_gridspec(3, 2, height_ratios=[0.55, 0.72, 2.25], hspace=0.42, wspace=0.25)

    # Header banner
    ax_hdr = fig.add_subplot(gs[0, :])
    ax_hdr.axis("off")
    banner = FancyBboxPatch(
        (0.0, 0.05),
        1.0,
        0.9,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        facecolor=_BRAND_DARK,
        edgecolor="none",
        transform=ax_hdr.transAxes,
    )
    ax_hdr.add_patch(banner)
    ax_hdr.text(
        0.025,
        0.62,
        f"Instagram @{username} — Resumen Semanal",
        color="#FFFFFF",
        fontsize=15,
        fontweight="bold",
        va="center",
        transform=ax_hdr.transAxes,
    )
    ax_hdr.text(
        0.025,
        0.24,
        f"Periodo: {period_label}   |   Publicaciones en el rango: {len(posts)}",
        color="#D8F3DC",
        fontsize=10,
        va="center",
        transform=ax_hdr.transAxes,
    )
    if followers:
        ax_hdr.text(
            0.975,
            0.48,
            f"{_fmt_num(followers)} seguidores",
            color="#FFFFFF",
            fontsize=11.5,
            fontweight="bold",
            ha="right",
            va="center",
            transform=ax_hdr.transAxes,
        )

    # KPI cards row
    ax_kpi = fig.add_subplot(gs[1, :])
    ax_kpi.axis("off")
    ax_kpi.set_xlim(-0.005, 1.005)
    ax_kpi.set_ylim(-0.02, 1.04)
    kpis = [
        ("Alcance 7d", _fmt_num(reach_kpi), _BRAND_PRIMARY),
        ("Visualizaciones", _fmt_num(views_kpi), _ACCENT_BLUE),
        ("Cuentas Activas", _fmt_num(engaged_kpi), _BRAND_LIGHT),
        ("Interacciones", _fmt_num(interactions_kpi), _ACCENT_AMBER),
        ("Visitas al Perfil", _fmt_num(profile_views_kpi), _ACCENT_CORAL),
    ]
    card_w = 0.182
    gap = 0.0225
    for idx, (lbl, val_str, accent) in enumerate(kpis):
        x0 = idx * (card_w + gap)
        card = FancyBboxPatch(
            (x0, 0.04),
            card_w,
            0.92,
            boxstyle="round,pad=0.004,rounding_size=0.04",
            facecolor=_CARD_BG,
            edgecolor=_CARD_BORDER,
            linewidth=1.1,
            transform=ax_kpi.transAxes,
        )
        ax_kpi.add_patch(card)
        bar_top = FancyBboxPatch(
            (x0 + 0.01, 0.86),
            card_w - 0.02,
            0.07,
            boxstyle="round,pad=0.0,rounding_size=0.02",
            facecolor=accent,
            edgecolor="none",
            transform=ax_kpi.transAxes,
        )
        ax_kpi.add_patch(bar_top)
        ax_kpi.text(
            x0 + card_w / 2,
            0.52,
            val_str,
            color=_TEXT_DARK,
            fontsize=16,
            fontweight="bold",
            ha="center",
            va="center",
            transform=ax_kpi.transAxes,
        )
        ax_kpi.text(
            x0 + card_w / 2,
            0.19,
            lbl,
            color=_TEXT_MUTED,
            fontsize=9,
            ha="center",
            va="center",
            transform=ax_kpi.transAxes,
        )

    # Bottom-left: Daily Reach time series
    ax_line = fig.add_subplot(gs[2, 0])
    ax_line.set_facecolor(_CARD_BG)
    if daily_reach:
        dates = [str(d.get("date", "")) for d in daily_reach]
        vals = [_safe_int(d.get("reach")) for d in daily_reach]
        xs = list(range(len(dates)))
        ax_line.plot(xs, vals, color=_BRAND_PRIMARY, linewidth=2.5, marker="o", markersize=6.5)
        ax_line.fill_between(xs, vals, color=_BRAND_LIGHT, alpha=0.22)
        max_v = max(vals) if vals else 1
        ax_line.set_ylim(0, max(max_v * 1.28, 5))
        for x, y in zip(xs, vals):
            ax_line.text(x, y + max(max_v * 0.04, 0.4), _fmt_num(y), ha="center", va="bottom", fontsize=8.5, color=_TEXT_DARK, fontweight="bold")
        ax_line.set_xticks(xs)
        ax_line.set_xticklabels(dates, fontsize=8.5, color=_TEXT_MUTED)
    elif posts:
        labels = [_short_label(str(p.get("caption_preview") or f"Post {i+1}"), 12) for i, p in enumerate(posts[:7])]
        vals = [_safe_int((p.get("insights") or {}).get("reach")) for p in posts[:7]]
        xs = list(range(len(labels)))
        ax_line.bar(xs, vals, color=_BRAND_PRIMARY, width=0.55)
        max_v = max(vals) if vals else 1
        ax_line.set_ylim(0, max(max_v * 1.25, 5))
        for x, y in zip(xs, vals):
            ax_line.text(x, y + max(max_v * 0.03, 0.3), _fmt_num(y), ha="center", va="bottom", fontsize=8.5, color=_TEXT_DARK)
        ax_line.set_xticks(xs)
        ax_line.set_xticklabels(labels, fontsize=8, rotation=18, ha="right", color=_TEXT_MUTED)
    else:
        ax_line.text(0.5, 0.5, "Sin datos diarios disponibles", ha="center", va="center", color=_TEXT_MUTED, transform=ax_line.transAxes)
    ax_line.set_title("Alcance Diario (últimos 7 días)", fontsize=11, fontweight="bold", color=_TEXT_DARK, pad=10)
    ax_line.set_axisbelow(True)
    ax_line.grid(axis="y", color=_GRID_COLOR, linestyle="--", linewidth=0.8)
    ax_line.spines["top"].set_visible(False)
    ax_line.spines["right"].set_visible(False)
    ax_line.tick_params(axis="y", labelsize=8.5, colors=_TEXT_MUTED)

    # Bottom-right: Engagement breakdown
    ax_bar = fig.add_subplot(gs[2, 1])
    ax_bar.set_facecolor(_CARD_BG)
    eng_labels = ["Me gusta", "Comentarios", "Guardados", "Compartidos"]
    eng_vals = [total_likes, total_comments, total_saved, total_shares]
    eng_colors = [_BRAND_PRIMARY, _ACCENT_BLUE, _ACCENT_AMBER, _BRAND_LIGHT]
    y_pos = list(range(len(eng_labels)))
    bars = ax_bar.barh(y_pos, eng_vals, color=eng_colors, height=0.55)
    max_eng = max(eng_vals) if eng_vals else 1
    ax_bar.set_xlim(0, max(max_eng * 1.25, 5))
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(eng_labels, fontsize=9.5, color=_TEXT_DARK)
    ax_bar.invert_yaxis()
    for bar, v in zip(bars, eng_vals):
        ax_bar.text(
            v + max(max_eng * 0.03, 0.2),
            bar.get_y() + bar.get_height() / 2,
            _fmt_num(v),
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
            color=_TEXT_DARK,
        )
    ax_bar.set_title("Interacciones en Publicaciones del Rango", fontsize=11, fontweight="bold", color=_TEXT_DARK, pad=10)
    ax_bar.set_axisbelow(True)
    ax_bar.grid(axis="x", color=_GRID_COLOR, linestyle="--", linewidth=0.8)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.tick_params(axis="x", labelsize=8.5, colors=_TEXT_MUTED)

    fig.subplots_adjust(left=0.07, right=0.97, top=0.95, bottom=0.10)
    return _fig_to_png_bytes(fig)


def _render_top_posts_chart(period_label: str, posts: list[dict[str, Any]]) -> bytes:
    ranked = sorted(
        [p for p in posts if isinstance(p, dict)],
        key=lambda p: (
            _safe_int((p.get("insights") or {}).get("views")),
            _safe_int((p.get("insights") or {}).get("reach")),
            _safe_int(p.get("likes")),
        ),
        reverse=True,
    )[:6]

    labels: list[str] = []
    reaches: list[int] = []
    views: list[int] = []
    interactions: list[int] = []
    for idx, p in enumerate(ranked, start=1):
        ins = p.get("insights") if isinstance(p.get("insights"), dict) else {}
        mtype = str(p.get("media_type") or "POST").upper()
        tag = "REEL" if "REEL" in mtype else ("CARRUSEL" if "CAROUSEL" in mtype else "POST")
        cap = _short_label(str(p.get("caption_preview") or f"Publicación {idx}"), 28)
        labels.append(f"[{tag}] {cap}")
        reaches.append(_safe_int(ins.get("reach")))
        views.append(_safe_int(ins.get("views")))
        inter = _safe_int(ins.get("total_interactions")) or (
            _safe_int(p.get("likes"))
            + _safe_int(p.get("comments"))
            + _safe_int(ins.get("saved"))
            + _safe_int(ins.get("shares"))
        )
        interactions.append(inter)

    fig_h = max(4.2, 1.8 + len(ranked) * 0.72)
    fig = Figure(figsize=(11, fig_h), dpi=180, facecolor=_BG_COLOR)
    ax = fig.add_subplot(111)
    ax.set_facecolor(_CARD_BG)

    y = list(range(len(ranked)))
    h = 0.25
    b_views = ax.barh([yi - h for yi in y], views, height=h, color=_ACCENT_BLUE, label="Visualizaciones")
    b_reach = ax.barh(y, reaches, height=h, color=_BRAND_PRIMARY, label="Alcance")
    b_inter = ax.barh([yi + h for yi in y], interactions, height=h, color=_ACCENT_AMBER, label="Interacciones")

    max_val = max(views + reaches + interactions + [5])
    ax.set_xlim(0, max_val * 1.18)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9, color=_TEXT_DARK)
    ax.invert_yaxis()

    for bars in (b_views, b_reach, b_inter):
        for bar in bars:
            w = bar.get_width()
            if w > 0:
                ax.text(
                    w + max_val * 0.015,
                    bar.get_y() + bar.get_height() / 2,
                    _fmt_num(w),
                    va="center",
                    ha="left",
                    fontsize=8,
                    color=_TEXT_DARK,
                )

    ax.set_title(
        f"Rendimiento por Publicación en Instagram ({period_label})",
        fontsize=12.5,
        fontweight="bold",
        color=_BRAND_DARK,
        pad=14,
    )
    ax.legend(loc="lower right", frameon=True, facecolor=_CARD_BG, edgecolor=_CARD_BORDER, fontsize=9)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=_GRID_COLOR, linestyle="--", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", labelsize=8.5, colors=_TEXT_MUTED)
    fig.subplots_adjust(left=0.34, right=0.96, top=0.88, bottom=0.12)
    return _fig_to_png_bytes(fig)


def _render_ads_and_tiktok_chart(
    period_label: str,
    meta_ads_metrics: list[dict[str, Any]],
    tiktok_videos: list[dict[str, Any]],
    tiktok_captures: list[dict[str, Any]],
) -> bytes | None:
    has_ads = bool(meta_ads_metrics)
    has_tt = bool(tiktok_videos or tiktok_captures)
    if not has_ads and not has_tt:
        return None

    cols = 2 if (has_ads and has_tt) else 1
    fig = Figure(figsize=(11, 4.8), dpi=180, facecolor=_BG_COLOR)

    panel_idx = 1
    if has_ads:
        ax_ads = fig.add_subplot(1, cols, panel_idx)
        panel_idx += 1
        ax_ads.set_facecolor(_CARD_BG)
        top_ads = meta_ads_metrics[:6]
        ad_names = [_short_label(str(a.get("campaign_name") or a.get("ad_name") or f"Campaña {i+1}"), 22) for i, a in enumerate(top_ads)]
        clicks = [_safe_int(a.get("clicks")) for a in top_ads]
        spends = [_safe_float(a.get("spend")) for a in top_ads]
        y = list(range(len(top_ads)))
        bars = ax_ads.barh(y, clicks, color=_ACCENT_BLUE, height=0.52)
        max_c = max(clicks + [5])
        ax_ads.set_xlim(0, max_c * 1.32)
        ax_ads.set_yticks(y)
        ax_ads.set_yticklabels(ad_names, fontsize=8.8, color=_TEXT_DARK)
        ax_ads.invert_yaxis()
        for bar, c, sp in zip(bars, clicks, spends):
            ax_ads.text(
                c + max_c * 0.02,
                bar.get_y() + bar.get_height() / 2,
                f"{_fmt_num(c)} clics (${sp:.2f})",
                va="center",
                ha="left",
                fontsize=8.2,
                color=_TEXT_DARK,
                fontweight="bold",
            )
        total_spend = sum(_safe_float(a.get("spend")) for a in meta_ads_metrics)
        total_clicks = sum(_safe_int(a.get("clicks")) for a in meta_ads_metrics)
        ax_ads.set_title(
            f"Meta Ads — Gasto ${total_spend:.2f} | {_fmt_num(total_clicks)} clics",
            fontsize=11,
            fontweight="bold",
            color=_BRAND_DARK,
            pad=10,
        )
        ax_ads.set_axisbelow(True)
        ax_ads.grid(axis="x", color=_GRID_COLOR, linestyle="--", linewidth=0.8)
        ax_ads.spines["top"].set_visible(False)
        ax_ads.spines["right"].set_visible(False)

    if has_tt:
        ax_tt = fig.add_subplot(1, cols, panel_idx)
        ax_tt.set_facecolor(_CARD_BG)
        if tiktok_videos:
            top_tt = sorted(tiktok_videos, key=lambda v: _safe_int(v.get("view_count")), reverse=True)[:6]
            tt_labels = [_short_label(str(v.get("title") or v.get("video_description") or f"Video {i+1}"), 22) for i, v in enumerate(top_tt)]
            tt_views = [_safe_int(v.get("view_count")) for v in top_tt]
            tt_title = f"TikTok Orgánico — {_fmt_num(sum(tt_views))} vistas"
        else:
            tt_labels = []
            tt_views = []
            for idx, cap in enumerate(tiktok_captures[:6], start=1):
                acc_m = cap.get("account_metrics") if isinstance(cap.get("account_metrics"), dict) else {}
                vids = cap.get("videos") if isinstance(cap.get("videos"), list) else []
                if vids:
                    for v in vids[:4]:
                        tt_labels.append(_short_label(str(v.get("title") or f"Video {len(tt_labels)+1}"), 22))
                        tt_views.append(_safe_int(v.get("views")))
                elif acc_m:
                    tt_labels.append(f"Captura {idx}")
                    tt_views.append(_safe_int(acc_m.get("views")))
            tt_title = f"TikTok (Capturas) — {_fmt_num(max(tt_views) if tt_views else 0)} máx. vistas"

        if tt_labels:
            y = list(range(len(tt_labels)))
            bars = ax_tt.barh(y, tt_views, color=_BRAND_PRIMARY, height=0.52)
            max_v = max(tt_views + [5])
            ax_tt.set_xlim(0, max_v * 1.25)
            ax_tt.set_yticks(y)
            ax_tt.set_yticklabels(tt_labels, fontsize=8.8, color=_TEXT_DARK)
            ax_tt.invert_yaxis()
            for bar, val in zip(bars, tt_views):
                ax_tt.text(
                    val + max_v * 0.02,
                    bar.get_y() + bar.get_height() / 2,
                    _fmt_num(val),
                    va="center",
                    ha="left",
                    fontsize=8.5,
                    fontweight="bold",
                    color=_TEXT_DARK,
                )
        ax_tt.set_title(tt_title, fontsize=11, fontweight="bold", color=_BRAND_DARK, pad=10)
        ax_tt.set_axisbelow(True)
        ax_tt.grid(axis="x", color=_GRID_COLOR, linestyle="--", linewidth=0.8)
        ax_tt.spines["top"].set_visible(False)
        ax_tt.spines["right"].set_visible(False)

    fig.suptitle(f"Canales Complementarios ({period_label})", fontsize=12.5, fontweight="bold", color=_TEXT_DARK, y=0.98)
    fig.subplots_adjust(left=0.22 if cols == 1 else 0.18, right=0.96, top=0.84, bottom=0.12, wspace=0.45)
    return _fig_to_png_bytes(fig)


def generate_weekly_metrics_charts(
    *,
    period_label: str,
    ig_metrics: dict[str, Any],
    meta_ads_metrics: list[dict[str, Any]] | None = None,
    tiktok_videos: list[dict[str, Any]] | None = None,
    tiktok_captures: list[dict[str, Any]] | None = None,
) -> list[tuple[str, str, bytes]]:
    """Generate PNG charts (`[(filename, caption, png_bytes), ...]`) for weekly reports."""
    charts: list[tuple[str, str, bytes]] = [
        (
            "01_resumen_instagram.png",
            f"📊 Instagram — Resumen semanal ({period_label})",
            _render_ig_overview_chart(period_label, ig_metrics),
        )
    ]

    posts = ig_metrics.get("posts") if isinstance(ig_metrics.get("posts"), list) else []
    if posts:
        charts.append(
            (
                "02_top_publicaciones_ig.png",
                f"🔥 Rendimiento por publicación en Instagram ({period_label})",
                _render_top_posts_chart(period_label, posts),
            )
        )

    ads_tt_bytes = _render_ads_and_tiktok_chart(
        period_label,
        meta_ads_metrics or [],
        tiktok_videos or [],
        tiktok_captures or [],
    )
    if ads_tt_bytes:
        charts.append(
            (
                "03_ads_y_tiktok.png",
                f"📣 Meta Ads y TikTok ({period_label})",
                ads_tt_bytes,
            )
        )

    return charts
