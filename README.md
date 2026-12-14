# MolPAL — przygotowanie danych i pilotaż D-MPNN

Notebook `01_data_to_postgresql.ipynb` realizuje pierwszy etap projektu z prezentacji:
pobranie Enamine50k, walidację SMILES przez RDKit, deduplikację i import do PostgreSQL.
Źródłowy plik ma 49 706 rekordów. Liczbę cząsteczek po walidacji pokazuje notebook.

## Uruchomienie (PowerShell)

W tym folderze, z działającym Docker Desktop:

```powershell
uv venv .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
.venv/Scripts/python -m ipykernel install --prefix .venv --name molpal --display-name 'Python 3 (MolPAL)'
# Tylko przy pierwszym uruchomieniu:
Copy-Item .env.example .env
docker compose up -d --wait
.venv/Scripts/jupyter notebook
```

Otwórz notebook i wykonaj wszystkie komórki po kolei. Port hosta to **5433**,
baza i użytkownik to `molpal`. Ustawienia połączenia znajdują się w lokalnym `.env`.
Hasło przykładowe służy do lokalnego środowiska deweloperskiego.

Zweryfikowane wersje bibliotek są zapisane w `requirements-lock.txt` (Windows,
Python 3.12). Aby odtworzyć użyte środowisko, zamiast `requirements.txt` zainstaluj
`requirements-lock.txt`.

Notebook został wykonany od początku do końca: do bazy trafiło **49 699**
unikalnych cząsteczek, bez błędnych SMILES i brakujących wyników; usunięto
7 duplikatów. Sprawdzono również powtórny import bez wzrostu liczby rekordów.

Jeśli Docker nie jest w PATH, użyj
`& 'C:\Program Files\Docker\Docker\resources\bin\docker.exe' compose up -d --wait`.

Import tworzy `molpal.datasets` i `molpal.molecules`; jego ponowne wykonanie
odświeża ten zbiór w jednej transakcji. Dane PostgreSQL są przechowywane
w wolumenie Compose. `docker compose down` zatrzymuje bazę, zachowując dane.

Pobrane pliki, raporty, środowisko oraz `.env` są pomijane przez Git.
Pierwsze pobranie wymaga Internetu; późniejsze uruchomienia korzystają z lokalnego
pliku po sprawdzeniu SHA-256. Źródło jest przypięte do konkretnego commita.

## Dane

- [Zbiór autorów MolPAL](https://github.com/coleygroup/molpal/tree/main/data)
- [Publikacja i opis danych](https://pmc.ncbi.nlm.nih.gov/articles/PMC8188596/)
- Cel: kinaza tymidylanowa, PDB 4UNN; docking: AutoDock Vina.
- Niższy wynik dockingu (kcal/mol) jest lepszy.
- Kanoniczne SMILES zachowują stereochemię. Nie normalizujemy tautomerów ani soli.
- Przy duplikatach zachowujemy pierwszy rekord, bez wybierania według wyniku.

## Pilotaż regresji D-MPNN

[Notebook 02](02_dmpnn_pilot.ipynb) buduje grafy cząsteczek w RDKit i trenuje
sieć D-MPNN na losowej próbce 5 120 cząsteczek. Pozostałe pliki zawierają
[implementację modelu](dmpnn.py) i [raport postępu](output/pdf/molpal-raport-postepu.pdf).

Do wykonania notebooka 02 najpierw wygeneruj `data/processed/molecules.csv`
etapem kontroli jakości z notebooka 01. Zainstaluj PyTorch CPU w tym samym
środowisku (uruchomienie zweryfikowano z wersją 2.15.0+cpu):

```powershell
uv pip install --python .venv/Scripts/python.exe "torch==2.15.0+cpu" --index-url https://download.pytorch.org/whl/cpu
```

Wykonaj notebook 02 w kernelu MolPAL. Ten etap czyta lokalny CSV i nie wymaga
działającego PostgreSQL. Pilotaż porównuje błąd regresji z prognozą stałą.
W kolejnym etapie porównamy strategie uczenia aktywnego przy wspólnym budżecie
odkrywania etykiet i zmierzymy odzysk najlepszych wyników ze zbioru.
