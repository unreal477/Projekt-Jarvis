using System;

namespace OrdnerLib
{
    public static class OrdnerWerkzeug
    {
        public static bool Erstellen(string pfad)
        {
            try
            {
                System.IO.Directory.CreateDirectory(pfad);
                return true;
            }
            catch (Exception ex) when (ex is ArgumentException
                or IOException
                or UnauthorizedAccessException
                or NotSupportedException)
            {
                return false;
            }
        }
    }
}