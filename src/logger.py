import logging
from colorama import init, Fore, Back, Style

# Initialize colorama
init(autoreset=True)

# Configure colorful logging
class ColorfulFormatter(logging.Formatter):
    COLORS = {
        logging.DEBUG: Fore.CYAN,
        logging.INFO: Fore.GREEN,
        logging.WARNING: Fore.YELLOW,
        logging.ERROR: Fore.RED,
        logging.CRITICAL: Fore.RED + Back.WHITE
    }

    def format(self, record):
        log_color = self.COLORS.get(record.levelno, '')
        record.levelname = f"{log_color}{record.levelname}{Style.RESET_ALL}"
        record.msg = f"{log_color}{record.msg}{Style.RESET_ALL}"
        return super().format(record)

# Set up colorful logging
handler = logging.StreamHandler()
handler.setFormatter(ColorfulFormatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)  # Set to DEBUG to see more details, INFO for less
logger.handlers = [handler]
