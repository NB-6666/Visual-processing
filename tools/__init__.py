
AUTO_TOOLS = []


def tool(func):
    AUTO_TOOLS.append(func)
    return func