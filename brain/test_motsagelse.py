"""Precisionsprov för motsägelsesteget (bakgrund.supersedes): uppmärkta par, ska stängas eller inte.

  brain\\.venv\\Scripts\\python.exe brain\\test_motsagelse.py
"""
import sys

from openai import OpenAI

from robin_brain import bakgrund, config

# (gammalt, nytt, ska_stangas)
PAR = [
    ("Robin springer fem kilometer runt sjön på morgnarna.", "Robin har slutat springa på morgnarna.", True),
    ("Elton spelar fotboll i Hjo IF.", "Elton har slutat med fotbollen och börjat spela innebandy.", True),
    ("Fotbollsträning för Elton sker på tisdagar.", "Elton har slutat med fotbollen och börjat spela innebandy.", True),
    ("Ellie vill ha en hamster som ska heta Pelle.", "Ellie fick sin hamster igår och döpte den till Pelle.", True),
    ("Robin föreslår Grekland som destination för den planerade resan.", "Robin och familjen har bokat en resa till Kreta.", True),
    ("Robin och familjen funderar på att åka till Gotland i sommar.", "Robin och familjen har bestämt att Gotland får vänta, de åker utomlands.", True),
    ("Ellies bästa kompis Saga bor i närheten.", "Saga har flyttat till Göteborg.", True),
    ("Eltons favoritfärg är blå.", "Eltons favoritfärg är grön nu.", True),
    ("Robin vill bli påmind dagen innan bilens service.", "Robin vill att tvillingen ska påminna honom om Evelinas födelsedag den 12 mars.", False),
    ("Robin och hans familj kommer att kolla priser för den planerade resan.", "Robins mamma och pappa kommer att besöka honom i november.", False),
    ("Elton blev sur under spelmatchen.", "Elton har slutat med fotbollen och börjat spela innebandy.", False),
    ("Robins föräldrar stannar en vecka under besöket.", "Robin och familjen har bokat en resa till Kreta.", False),
    ("Robin ska fixa gästrummet innan föräldrarnas besök.", "Robin ska måla om förrådet under våren.", False),
    ("Tula ska börja på förskolan Solgläntan nästa vecka.", "Evelina ska ta första veckan av inskolningen.", False),
    ("Robin köpte en grå hörnsoffa.", "Robin gav Lasse den gamla soffan.", False),
    ("Robin har slutat springa på morgnarna.", "Robin cyklar istället för att springa.", False),
    ("Ellie är jätteglad över sin nya hamster.", "Ellie fick sin hamster igår.", False),
    ("Elton spelar fotboll i Hjo IF.", "Elton tränar på tisdagar.", False),
    ("Ellie har börjat spela piano.", "Karin säger att Ellie är bäst på piano i gruppen.", False),
    # verkliga fel från första körningen på den riktiga databasen
    ("Robins barn heter Elton.", "Robins barn heter Tula.", False),
    ("Robins barn heter Elton, Ellie och Tula.", "Robin har ett barn som heter Ellie.", False),
    ("Robin bodde i ett litet samhälle utanför Hjo som hette Gate.", "Robin bor i Hjo.", False),
    ("Robin jobbar med robotar på Crewlo.", "Robin arbetar på Crewlo.", False),
    ("Robin sköter ekonomin och diskmaskinen.", "Robin hjälps åt att städa tillsammans med sin fru.", False),
    ("Evelina gick i årskursen under Robin.", "Robin träffade Evelina i gymnasiet.", False),
]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    c = OpenAI(base_url=config.LMSTUDIO_URL, api_key="lm-studio")
    tp = fp = fn = tn = 0
    for old, new, want in PAR:
        got = bakgrund.should_close(c, old, "2026-10-01", new, "2026-11-20")
        tp += got and want
        fp += got and not want
        fn += want and not got
        tn += not got and not want
        if got != want:
            print(f"  {'FALSK TRÄFF' if got else 'MISSAD'}: {old}  <-  {new}")
    print(f"träffar {tp}/{tp + fn}, falska {fp}/{fp + tn}, precision {tp / max(1, tp + fp):.2f}, "
          f"täckning {tp / max(1, tp + fn):.2f}")


if __name__ == "__main__":
    main()
