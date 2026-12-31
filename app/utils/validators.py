import re

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MOBILE_RE = re.compile(r"^[0-9+\-\s]{7,20}$")
PWD_RE = re.compile(r"^(?=.*[A-Za-z])(?=.*\d).{6,}$")
