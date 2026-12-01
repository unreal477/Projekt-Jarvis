using System;
using OrdnerLib;
using System.Diagnostics;
using System.Reflection;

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
        var psi = new ProcessStartInfo
        {
            FileName = "notify-end",
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true
        };

        psi.ArgumentList.Add("-u");
        psi.ArgumentList.Add(urgency);
        psi.ArgumentList.Add("-t");
        psi.ArgumentList.Add(expireMs.ToString());
        psi.ArgumentList.Add("-a");
        psi.ArgumentList.Add("Terminplaner");
        psi.ArgumentList.Add(title);
        psi.ArgumentList.Add(body);

        using var process = Process.Start(psi);
        process?.WaitForExit();
    }
}