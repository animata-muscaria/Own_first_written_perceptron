def ist_primzahl(n):
    if n < 2:
        return False
    for teiler in range(2, int(n ** 0.5) + 1):
        if n % teiler == 0:
            return False
    return True


def erste_primzahlen(anzahl):
    primzahlen = []
    zahl = 2
    while len(primzahlen) < anzahl:
        if ist_primzahl(zahl):
            primzahlen.append(zahl)
        zahl += 1
    return primzahlen


if __name__ == "__main__":
    primzahlen = erste_primzahlen(100)
    for primzahl in primzahlen:
        print(primzahl)
