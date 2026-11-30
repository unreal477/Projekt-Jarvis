using System;
using OrdnerLib;

while (true)
{
    Console.Write("Welchen Ordnernamen moechten Sie anlegen ( oder 'exit' zum beenden)?");
    string? eingabe = Console.ReadLine()?.Trim();

    if (string.IsNullOrWhiteSpace(eingabe))
    {
       Console.WriteLine("Bitte einen Namen eingeben.");
       continue;
    }

    if (eingabe.Equals("exit", StringComparison.OrdinalIgnoreCase))
    {
        Console.WriteLine("Beendet.");
        break;
    }

    bool erstellt = OrdnerWerkzeug.Erstellen(eingabe);
    Console.WriteLine(erstellt
        ? $"Ordner '{eingabe}' wurde erstellt."
        : $"Konnte '{eingabe}' nicht erstellen.");
}