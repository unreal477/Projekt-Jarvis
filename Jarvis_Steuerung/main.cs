using System;
using System.Diagnostics;
using OrdnerLib;

LinuxNotifier.ShowReminder(
    title: "Test-Termin in 15 minuten.",
    body: "Test",
    urgency: "critical"
);

while (true)
{
    Console.Write("Welchen Ordnernamen moechtest du anlegen ( oder 'exit' zum beenden)?");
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

public static class LinuxNotifier
{
    public static void ShowReminder(string title, string body, string urgency = "normal", int expireMs = 8000)
    {
        string normalized = urgency.ToLowerInvariant();
        string saferUrgency = normalized switch
        {
            "low" or "normal" or "critical" => normalized,
            _ => "normal"
        };

        try
        {
            var psi = new ProcessStartInfo
            {
                FileName = "notify-send",
                UseShellExecute = false
            };

            psi.ArgumentList.Add("-u");
            psi.ArgumentList.Add(saferUrgency);
            psi.ArgumentList.Add("-t");
            psi.ArgumentList.Add(Math.Max(100, expireMs).ToString());
            psi.ArgumentList.Add("-a");
            psi.ArgumentList.Add("Terminplaner");
            psi.ArgumentList.Add(title);
            psi.ArgumentList.Add(body);

            using var process = Process.Start(psi);
            process?.WaitForExit();
        }
        catch (Exception ex)
        {
            Console.WriteLine($"Benachrichtigung fehlgeschlagen: {ex.Message}");
        }
    }
}