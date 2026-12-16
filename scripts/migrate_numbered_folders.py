"""One-shot migration script to apply numbered monthly folders and 6 finance categories from 2026/11 onwards."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from billing_service import ensure_month_billing_structure  # noqa: E402
from config import load_settings  # noqa: E402
from drive_service import (  # noqa: E402
    FINANCE_FOLDER_NAME,
    PUBLICATIONS_FOLDER_NAME,
    RAW_VIDEOS_FOLDER_NAME,
    STATISTICS_FOLDER_NAME,
    TEMPLATES_FOLDER_NAME,
    VIDEO_TEMPLATES_FOLDER_NAME,
    _execute_with_retry,
    _get_drive_client,
    _strip_folder_number_prefix,
    ensure_current_month_folder,
)

TARGET_MONTHS = (("2026", "11"), ("2026", "12"))

CANONICAL_BY_STRIPPED_NAME = {
    "finanzas": FINANCE_FOLDER_NAME,
    "finanza": FINANCE_FOLDER_NAME,
    "videos crudos": RAW_VIDEOS_FOLDER_NAME,
    "video crudo": RAW_VIDEOS_FOLDER_NAME,
    "publicaciones": PUBLICATIONS_FOLDER_NAME,
    "publicaciones finales": PUBLICATIONS_FOLDER_NAME,
    "estadisticas": STATISTICS_FOLDER_NAME,
    "estadistica": STATISTICS_FOLDER_NAME,
    "plantillas": TEMPLATES_FOLDER_NAME,
    "plantilla": TEMPLATES_FOLDER_NAME,
    "plantillas de video": VIDEO_TEMPLATES_FOLDER_NAME,
    "plantilla de video": VIDEO_TEMPLATES_FOLDER_NAME,
}


def migrate(dry_run: bool = False) -> None:
    settings = load_settings()
    creds = settings.google_oauth_credentials or settings.google_application_credentials
    service = _get_drive_client(creds)

    for year_str, month_str in TARGET_MONTHS:
        res = ensure_current_month_folder(
            root_folder_id=settings.drive_root_folder_id,
            year_str=year_str,
            month_str=month_str,
            credentials_path=creds,
            create_if_missing=False,
        )
        if not res.folder_id:
            print(f"[SKIP] No existe {year_str}/{month_str} en Drive.")
            continue

        month_id = res.folder_id
        print(f"\n=== Migrando {year_str}/{month_str} (id={month_id}) ===")
        listed = _execute_with_retry(
            service.files().list(
                q=f"'{month_id}' in parents and mimeType = 'application/vnd.google-apps.folder' and trashed = false",
                fields="files(id, name)",
                supportsAllDrives=True,
                includeItemsFromAllDrives=True,
            ),
            f"list_month({year_str}/{month_str})",
        )
        for item in listed.get("files", []):
            fid = str(item["id"])
            current_name = str(item["name"])
            target_name = CANONICAL_BY_STRIPPED_NAME.get(_strip_folder_number_prefix(current_name))
            if target_name and current_name != target_name:
                print(f"  Renombrar: '{current_name}' -> '{target_name}' ({fid})")
                if not dry_run:
                    _execute_with_retry(
                        service.files().update(
                            fileId=fid,
                            body={"name": target_name},
                            fields="id, name",
                            supportsAllDrives=True,
                        ),
                        f"rename_folder({fid})",
                    )

        if not dry_run:
            ensure_current_month_folder(
                root_folder_id=settings.drive_root_folder_id,
                year_str=year_str,
                month_str=month_str,
                credentials_path=creds,
                create_if_missing=True,
            )
            bstruct = ensure_month_billing_structure(
                root_folder_id=settings.drive_root_folder_id,
                year_str=year_str,
                month_str=month_str,
                credentials_path=creds,
                create_if_missing=True,
            )
            assert bstruct is not None
            print("  Categorías Finanzas verificadas:", [c.drive_name for c in bstruct.category_folders.values()])


def main() -> None:
    parser = argparse.ArgumentParser(description="Migrar carpetas numeradas desde 2026/11.")
    parser.add_argument("--dry-run", action="store_true", help="Mostrar cambios sin escribir en Drive.")
    args = parser.parse_args()
    migrate(dry_run=args.dry_run)


if __name__ == "__main__":
    main()
