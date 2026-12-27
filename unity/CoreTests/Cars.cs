using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using Slipline.Core;

/// <summary>The cars of the garage, read from the game's catalogue: these tests cannot use its code, which needs Unity.</summary>
sealed class Car
{
    public string id, name, drivetrain;
    public float length, width, height;
    public VehicleParams handling;

    static Car[] all;
    public static Car[] All => all ??= Read().ToArray();

    static IEnumerable<Car> Read()
    {
        using var file = new StreamReader(typeof(Car).Assembly.GetManifestResourceStream("cars"));
        foreach (var entry in file.ReadToEnd().Split("new CarEntry").Skip(1).Where(e => e.Contains("physics =")))
        {
            string Text(string field) => Regex.Match(entry, field + " = \"([^\"]*)\"").Groups[1].Value;
            float Number(string field, string within) => float.Parse(Regex.Match(within, "\\b" + field + " = (-?[0-9.]+)f").Groups[1].Value, CultureInfo.InvariantCulture);
            var sheet = new VehicleParams();
            string values = Regex.Match(entry, "new VehicleParams \\{([^}]*)\\}").Groups[1].Value;
            foreach (Match m in Regex.Matches(values, "(\\w+) = (-?[0-9.]+)f"))
                typeof(VehicleParams).GetField(m.Groups[1].Value).SetValue(sheet, float.Parse(m.Groups[2].Value, CultureInfo.InvariantCulture));
            yield return new Car { id = Text("id"), name = Text("displayName"), drivetrain = Text("drivetrain"), length = Number("length", entry), width = Number("width", entry), height = Number("height", entry), handling = sheet.WithGameTune() };
        }
    }
}
