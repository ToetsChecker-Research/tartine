"""Onderwerpen waar iemand een Nederlandse chatbot als eerste naar vraagt.

Alleen titels van Wikipedia-artikelen. De antwoorden komen uit die artikelen
zelf (`bouw_standaard.py`), dus deze lijst kiest waarover het model goed moet
zijn en niet wat het zegt. De keuze volgt het voortgezet onderwijs: de Canon
van Nederland, aardrijkskunde, de natuurvakken, staatsinrichting, en de
bekendste personen en begrippen die in een les of een gesprek langskomen.

Een titel die niet (meer) als artikel bestaat, wordt bij het bouwen gemeld en
overgeslagen.
"""
import re

CANON = """
Hunebed | Limes (Romeinse rijk) | Willibrord | Karel de Grote | Hanze | Floris V van Holland=Floris V
Desiderius Erasmus=Erasmus | Karel V | Beeldenstorm | Willem van Oranje | Tachtigjarige Oorlog
Republiek der Zeven Verenigde Nederlanden | West-Indische Compagnie
Hugo de Groot (rechtsgeleerde) | Rembrandt van Rijn | Johannes Vermeer | Benedictus de Spinoza=Spinoza | Michiel de Ruyter
Christiaan Huygens | Antoni van Leeuwenhoek | Gouden Eeuw (Nederland) | Geschiedenis van de Nederlandse slavernij=de Nederlandse slavernij
Rampjaar 1672=het Rampjaar | Patriotten | Bataafse Republiek | Napoleon Bonaparte | Willem I der Nederlanden
Belgische Revolutie | Grondwetsherziening van 1848 | Johan Rudolph Thorbecke | Max Havelaar (boek)=de Max Havelaar
Kinderwetje van Van Houten | Vincent van Gogh | Verzuiling | Aletta Jacobs
Eerste Wereldoorlog | De Stijl | Piet Mondriaan | Crisis van de jaren 1930 | Tweede Wereldoorlog
Duitse aanval op Nederland in 1940 | Bombardement op Rotterdam | Anne Frank | Februaristaking
Holocaust | Hongerwinter | Indonesische Onafhankelijkheidsoorlog
Watersnood van 1953 | Deltawerken | Willem Drees | Annie M.G. Schmidt | Srebrenica
Suriname | Nederlandse Antillen | Europese Unie | Verdrag van Maastricht (1992)=het Verdrag van Maastricht | Euro
Johan Cruijff | Afsluitdijk | Zuiderzeewerken | Beatrix der Nederlanden | Willem-Alexander der Nederlanden
Máxima Zorreguieta=koningin Máxima | Juliana der Nederlanden | Wilhelmina der Nederlanden | Huis Oranje-Nassau
"""

AARDRIJKSKUNDE = """
Nederland | België | Duitsland | Frankrijk | Verenigd Koninkrijk | Spanje | Portugal | Italië
Zwitserland | Oostenrijk | Denemarken | Zweden | Noorwegen | Finland | Polen | Griekenland
Turkije | Rusland | Oekraïne | Verenigde Staten | Canada | Mexico (land)=Mexico | Brazilië | Argentinië
China | Japan | India | Indonesië | Australië (land)=Australië | Zuid-Afrika | Egypte | Marokko | Nigeria
Israël | Iran | Saoedi-Arabië | Ierland (land)=Ierland | IJsland | Luxemburg | Hongarije | Tsjechië
Europa | Azië | Afrika | Noord-Amerika | Zuid-Amerika | Oceanië | Antarctica
Amsterdam | Rotterdam | Den Haag | Utrecht (stad) | Eindhoven | Groningen (stad) | Maastricht
Leiden | Delft | Haarlem | Brussel (stad) | Antwerpen (stad) | Gent | Parijs | Londen | Berlijn
Rome (stad)=Rome | New York (stad) | Tokio | Peking | Moskou
Groningen (provincie) | Friesland | Drenthe | Overijssel | Flevoland | Gelderland
Utrecht (provincie) | Noord-Holland | Zuid-Holland | Zeeland | Noord-Brabant | Limburg (Nederlandse provincie)=Limburg
Vlaanderen | Wallonië | Randstad (gebied)=de Randstad | Waddenzee | Waddeneilanden | Noordzee | IJsselmeer
Rijn | Maas | Schelde | Amazone (rivier) | Nijl | Mount Everest | Alpen | Sahara
Polder | Dijk | Klimaat | Golfstroom | Vulkaan | Aardbeving | Tektoniek | Rivierdelta
"""

NATUUR = """
Fotosynthese | Cel (biologie) | DNA (biologie)=DNA | Gen | Evolutie (biologie) | Charles Darwin
Natuurlijke selectie | Ecosysteem | Voedselketen | Bacteriën | Virus (biologie) | Vaccin
Immuunsysteem | Bloedvat | Hart | Hersenen | Spijsvertering | Zenuwstelsel | Hormoon
Atoom | Molecuul | Element | Periodiek systeem | Water | Zuurstof (element)=zuurstof | Koolstofdioxide
Chemische reactie | Zuur (scheikunde) | Base (scheikunde) | Energie | Elektriciteit | Magnetisme
Zwaartekracht | Licht | Geluid | Temperatuur | Snelheid | Kracht=kracht
Isaac Newton | Albert Einstein | Relativiteitstheorie | Marie Curie | Radioactiviteit | Kernenergie
Zon | Maan | Aarde (planeet)=de Aarde | Zonnestelsel | Mars (planeet) | Jupiter (planeet) | Melkweg (sterrenstelsel)=de Melkweg | Oerknal
Zwart gat | Ster (hemellichaam) | Seizoen | Broeikaseffect | Opwarming van de Aarde | Duurzame energie
Windenergie | Zonne-energie | Aardgas | Aardolie | Recycling | Biodiversiteit
Galileo Galilei | Nicolaas Copernicus | Archimedes | Pythagoras | Stelling van Pythagoras
Priemgetal | Procent | Kansrekening | Statistiek | Algebra | Meetkunde
Computer | Internet | Kunstmatige intelligentie | Algoritme | Programmeren (computer)=programmeren
Smartphone | Alan Turing | Taalmodel
"""

MAATSCHAPPIJ = """
Democratie | Trias politica | Staten-Generaal (Nederland)=de Staten-Generaal | Tweede Kamer der Staten-Generaal=de Tweede Kamer
Eerste Kamer der Staten-Generaal=de Eerste Kamer | Kabinet (politiek)=een kabinet | Minister-president van Nederland | Koning der Nederlanden
Gemeente (bestuur) | Provincie=een provincie | Waterschap | Tweede Kamerverkiezingen
Politieke partij | Rechtsstaat | Universele Verklaring van de Rechten van de Mens
Rechtspraak | Hoge Raad der Nederlanden | Raad van State (Nederland) | Belasting (fiscaal)=belasting
Verenigde Naties | Noord-Atlantische Verdragsorganisatie=de NAVO | Europees Parlement | Europese Commissie | Inflatie | Economie
Kapitalisme | Communisme | Socialisme | Liberalisme | Fascisme | Nationaalsocialisme
Koude Oorlog | Berlijnse Muur=de Berlijnse Muur | Franse Revolutie | Industriële revolutie | Renaissance
Middeleeuwen | Romeinse Rijk | Oude Egypte | Reformatie | Verlichting (stroming)
Maarten Luther | Christendom | Islam | Jodendom | Hindoeïsme | Boeddhisme
Adolf Hitler | Winston Churchill | Martin Luther King | Nelson Mandela | Mahatma Gandhi
Julius Caesar | Alexander de Grote | Christoffel Columbus | Leonardo da Vinci | Wolfgang Amadeus Mozart
Ludwig van Beethoven | Johann Sebastian Bach | William Shakespeare | Joost van den Vondel
Sinterklaas | Koningsdag (Nederland)=Koningsdag | Bevrijdingsdag | Nationale Dodenherdenking | Kerstmis | Pasen | Ramadan
Elfstedentocht | Voetbal | Olympische Spelen | Schaatsen | Wielersport
Nederlands | Nederlandse grammatica | Nederlandse spellingregels=de Nederlandse spelling | Fries | Afrikaans
Profielwerkstuk | Voortgezet onderwijs in Nederland | Hoger algemeen voortgezet onderwijs=de havo | Voorbereidend wetenschappelijk onderwijs=het vwo | Gymnasium=het gymnasium
"""


# Bij het nalezen van alle korte antwoorden op 08-11-2026 afgekeurd: de
# inleiding in het corpus begint met een ingelaste voetnoot of is een
# doorverwijspagina, en de automatische controle zag dat niet.
AFGEKEURD = {
    "Antoni van Leeuwenhoek": "begint met een voetnoot over William Davidson",
    "DNA (biologie)": "voetnoot midden in de eerste zin ('DNA is een afkorting van ...')",
    "Eindhoven": "bronvermelding van de ANWB-atlas in de eerste zin",
    "Gymnasium": "eerste alinea is een opsomming van betekenissen",
    "Johann Sebastian Bach": "eerste zin ontbreekt, begint met 'Bach wordt ...'",
    "Mexico (land)": "voetnoot over de volledige naam in de eerste zin",
    "Wolfgang Amadeus Mozart": "voetnoot over 'Amadé, Amadeus en Amadeo' in de eerste zin",
    "Zeeland": "doorverwijspagina",
}


def titels() -> list[str]:
    uit: list[str] = []
    for blok in (CANON, AARDRIJKSKUNDE, NATUUR, MAATSCHAPPIJ):
        for regel in blok.strip().splitlines():
            uit += [t.strip() for t in regel.split("|") if t.strip()]
    gezien: set[str] = set()
    return [t for t in uit if not (t in gezien or gezien.add(t))]


def met_naam() -> list[tuple[str, str]]:
    """(artikeltitel, naam in een vraag). "Tweede Kamer der Staten-Generaal=de
    Tweede Kamer" vraagt naar "de Tweede Kamer"; zonder "=" is de naam de titel
    zonder haakjes."""
    uit = []
    for t in titels():
        titel, _, naam = t.partition("=")
        if titel.strip() in AFGEKEURD:
            continue
        uit.append((titel.strip(), naam.strip() or re.sub(r"\s*\([^)]*\)$", "", titel).strip()))
    return uit
