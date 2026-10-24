"""Stand-in for the func_timeout package the COMP90054 runner imports.

Matches here time nothing: every call runs to completion.
"""


class FunctionTimedOut(Exception):
    pass


def func_timeout(timeout, function, args=(), kwargs=None):
    return function(*args, **(kwargs or {}))
