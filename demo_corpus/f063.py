def balanced_brackets(text):
    stack = []
    pairs = {"(": ")", "[": "]", "{": "}"}
    for ch in text:
        if ch in pairs: stack.append(pairs[ch])
        elif ch in pairs.values() and (not stack or stack.pop() != ch): return False
    return not stack
