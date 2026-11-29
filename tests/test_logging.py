import logging

from mpn.support import setup_logger


def test_setup_logger_replaces_managed_handlers_and_appends_once(tmp_path):
    root_logger = logging.getLogger()
    initial_level = root_logger.level

    try:
        first_dir = tmp_path / "first"
        logger = setup_logger(first_dir)
        setup_logger(first_dir)

        managed_handlers = [
            handler
            for handler in logger.handlers
            if getattr(handler, "_mpn_managed", False)
        ]
        assert len(managed_handlers) == 2

        logger.info("first message")
        first_log = first_dir / "stdout.txt"
        assert first_log.read_text(encoding="utf-8").count("first message") == 1

        second_dir = tmp_path / "second"
        setup_logger(second_dir)
        logger.info("second message")

        assert first_log.read_text(encoding="utf-8").count("second message") == 0
        assert (second_dir / "stdout.txt").read_text(
            encoding="utf-8"
        ).count("second message") == 1
    finally:
        for handler in root_logger.handlers[:]:
            if getattr(handler, "_mpn_managed", False):
                root_logger.removeHandler(handler)
                handler.close()
        root_logger.setLevel(initial_level)
