#!/usr/bin/env bash
set -euo pipefail # Bricht sofort ab, falls ein Befehl oder Compiler-Schritt fehlschlaegt

mkdir -p build # Build-Ordner anlegen, falls er noch nicht existiert

# Alle .cpp-Dateien in den Projekt-Unterordnern sammeln und in ein Binary bauen
g++ -std=c++20 -Wall -Wextra -I. $(find Jarvis Neuronale-Netz -name "*.cpp") -o build/jarvis_all

echo "[OK] Build erfolgreich. Starte Programm..."
./build/jarvis_all # Gebautes Programm starten