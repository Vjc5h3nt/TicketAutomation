import subprocess
import os
import signal
import sys
import psutil

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSOR_SCRIPT = os.path.join(BASE_DIR, "email_processor.py")
PID_FILE = os.path.join(BASE_DIR, "data", "email_processor.pid")
LOG_FILE = os.path.join(BASE_DIR, "data", "email_processor.log")

# Process Configs
CONFIGS = {
    "email": {
        "script": os.path.join(BASE_DIR, "email_processor.py"),
        "pid": os.path.join(BASE_DIR, "data", "email_processor.pid"),
        "log": os.path.join(BASE_DIR, "data", "email_processor.log"),
    },
    "jira": {
        "script": os.path.join(BASE_DIR, "jira_processor.py"),
        "pid": os.path.join(BASE_DIR, "data", "jira_processor.pid"),
        "log": os.path.join(BASE_DIR, "data", "jira_processor.log"),
    }
}

def start_processor(proc_type="email"):
    """Starts a processor as a background process."""
    if proc_type not in CONFIGS: return "Invalid processor type."
    conf = CONFIGS[proc_type]
    
    if is_processor_running(proc_type):
        return f"{proc_type.capitalize()} processor is already running."

    try:
        log_f = open(conf["log"], "a")
        process = subprocess.Popen(
            [sys.executable, conf["script"]],
            stdout=log_f,
            stderr=subprocess.STDOUT,
            cwd=BASE_DIR,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == 'nt' else 0
        )
        
        with open(conf["pid"], "w") as f:
            f.write(str(process.pid))
            
        return f"{proc_type.capitalize()} processor started with PID {process.pid}."
    except Exception as e:
        return f"Error starting {proc_type}: {e}"

def stop_processor(proc_type="email"):
    """Stops the running processor."""
    if proc_type not in CONFIGS: return "Invalid processor type."
    conf = CONFIGS[proc_type]
    
    if not os.path.exists(conf["pid"]):
        return f"No PID file found for {proc_type}."

    try:
        with open(conf["pid"], "r") as f:
            pid = int(f.read().strip())
        
        if psutil.pid_exists(pid):
            process = psutil.Process(pid)
            for child in process.children(recursive=True):
                child.terminate()
            process.terminate()
            process.wait(timeout=5)
            
        if os.path.exists(conf["pid"]):
            os.remove(conf["pid"])
            
        return f"{proc_type.capitalize()} processor stopped."
    except psutil.NoSuchProcess:
        if os.path.exists(conf["pid"]):
            os.remove(conf["pid"])
        return "Process was already dead."
    except Exception as e:
        return f"Error stopping {proc_type}: {e}"

def is_processor_running(proc_type="email"):
    """Checks if a processor is currently running."""
    if proc_type not in CONFIGS: return False
    pid_file = CONFIGS[proc_type]["pid"]
    
    if not os.path.exists(pid_file):
        return False
    
    try:
        with open(pid_file, "r") as f:
            pid = int(f.read().strip())
        return psutil.pid_exists(pid) and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except:
        return False

def get_latest_logs(proc_type="email", n=8):
    """Returns the last n lines of the processor log."""
    if proc_type not in CONFIGS: return "Invalid type."
    log_file = CONFIGS[proc_type]["log"]
    
    if not os.path.exists(log_file):
        return "No log file found."
    
    try:
        with open(log_file, "r") as f:
            lines = [line for line in f.readlines() if line.strip()]
            return "".join(lines[-n:])
    except Exception as e:
        return f"Error reading logs: {e}"

# Legacy functions for compatibility
def start_email_processor(): return start_processor("email")
def stop_email_processor(): return stop_processor("email")
