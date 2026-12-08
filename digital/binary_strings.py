"""Conversion between text and neuron patterns: 8 neurons (ASCII bits) per character, each neuron 0 or 1."""


def char_to_bits(c):
    """One character -> its 8 ASCII bits as 0 / 1."""
    byte = format(ord(c), '08b')
    return [int(bit) for bit in byte]


def string_to_pattern(string):
    """A string -> one long pattern of 0 / 1 (8 values per character)."""
    pattern = []
    for char in string:
        pattern.extend(char_to_bits(char))
    return pattern


def bits_to_char(bits):
    """8 neuron states -> one character."""
    binary_str = ''.join('1' if bit == 1 else '0' for bit in bits)
    return chr(int(binary_str, 2))


def pattern_to_string(pattern):
    """A full pattern -> the string it spells, 8 neurons at a time."""
    chars = []
    for i in range(0, len(pattern), 8):
        chars.append(bits_to_char(pattern[i:i + 8]))
    return ''.join(chars)
