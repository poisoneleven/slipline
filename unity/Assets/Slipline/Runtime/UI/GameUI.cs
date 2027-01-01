using System;
using System.Collections.Generic;
using Slipline.Core;
using UnityEngine;
using UnityEngine.UI;

namespace Slipline
{
    /// <summary>
    /// All screens: main menu, choice of map, loading a map, garage (car, paint, stats), settings, records
    /// (top 10 of each map), pause and results, plus the in-run HUD (HudView). Screens are built once
    /// at startup and shown or hidden as the GameManager changes state.
    /// </summary>
    public class GameUI : MonoBehaviour
    {
        GameManager gm;
        Canvas canvas;
        RectTransform safe, backFull, backVignette;
        RectTransform menu, maps, loading, garage, settings, credits, records, pause, results;
        Image fade;
        HudView hud;
        RectTransform returnTo; // screen to go back to from settings

        public bool OnMainMenu => menu != null && menu.gameObject.activeSelf;

        public void Init(GameManager gm)
        {
            this.gm = gm;
            UIKit.EnsureEventSystem();
            canvas = UIKit.CreateCanvas(transform, "Canvas", 10);
            backVignette = UIKit.Backdrop(canvas.transform, "BackdropMenu", true);
            backFull = UIKit.Backdrop(canvas.transform, "Backdrop", false);
            safe = UIKit.Stretch(UIKit.Node(canvas.transform, "SafeArea"));
            safe.gameObject.AddComponent<SafeArea>();

            hud = safe.gameObject.AddComponent<HudView>();
            hud.Init(gm, canvas, safe);
            BuildMenu();
            BuildMaps();
            BuildLoading();
            BuildGarage();
            BuildSettings();
            BuildCredits();
            BuildRecords();
            BuildPause();
            BuildResults();
            // black between two scenes; everything else on the screen lies on top of it
            fade = UIKit.Image(canvas.transform, "Fade", Color.black);
            UIKit.Stretch(fade.rectTransform);
            fade.rectTransform.SetAsFirstSibling();
            gm.StateChanged += OnState;
        }

        public void ApplySettings() { if (hud != null) hud.ApplySettings(); }

        /// <summary>How dark the picture behind the menus and displays is: 1 = black.</summary>
        public void SetFade(float dark)
        {
            fade.enabled = dark > 0f;
            fade.color = new Color(0f, 0f, 0f, dark * dark * (3f - 2f * dark));
        }

        void ShowOnly(RectTransform screen, bool dim)
        {
            foreach (var s in new[] { menu, maps, loading, garage, settings, credits, records, pause, results })
                if (s != null) s.gameObject.SetActive(s == screen);
            if (gm.Ring != null) gm.Ring.wanted = screen == loading;
            bool full = dim || (screen != null && (screen == maps || screen == loading || screen == settings || screen == credits || screen == records));
            backFull.gameObject.SetActive(full);
            backVignette.gameObject.SetActive(!full && screen == menu);
        }

        void OnState(GameManager.State s)
        {
            switch (s)
            {
                case GameManager.State.Menu:
                    hud.Show(false);
                    ShowMenu();
                    break;
                case GameManager.State.Playing:
                case GameManager.State.Ending:
                    gm.Chase.SetMenuFraming(null);
                    ShowOnly(null, false);
                    hud.Show(true);
                    break;
                case GameManager.State.Paused:
                    ShowOnly(pause, true);
                    break;
                case GameManager.State.Results:
                    hud.Show(false);
                    ShowResults(gm.LastResult);
                    break;
            }
        }

        // ------------------------------------------------------------------------------------
        // Shared pieces

        RectTransform MakeScreen(string name)
        {
            var rt = UIKit.Stretch(UIKit.Node(safe, name));
            rt.gameObject.SetActive(false);
            return rt;
        }

        Text Title(RectTransform screen, string text, Action back)
        {
            var t = UIKit.Label(screen, UIKit.Spaced(text, 3), 19, UIKit.Accent, TextAnchor.MiddleCenter, FontStyle.Italic);
            t.fontStyle = FontStyle.Normal;
            t.horizontalOverflow = HorizontalWrapMode.Overflow; // one line, even when wider than the gap
            UIKit.Row(t.rectTransform, true, 14f, 40f, 100f);
            if (back != null)
            {
                var b = UIKit.Ghost(screen, "\u2039  Back", 14, back);
                UIKit.Place(b.rt, new Vector2(0f, 1f), new Vector2(0f, 1f), new Vector2(14f, -14f), new Vector2(88f, 38f));
                TouchZones.Block(b.rt);
            }
            return t;
        }

        // ------------------------------------------------------------------------------------
        // Main menu

        void BuildMenu()
        {
            menu = MakeScreen("Menu");
            // the title as far from the top as the buttons are from the bottom; the car drifts in the middle between them
            const float edge = 50f, logo = 350f; // the title's width; the drawing (tools/title) is 732 x 158
            UIKit.Place(UIKit.Picture(menu, "Title", "Slipline/UI/title"), new Vector2(0.5f, 1f), new Vector2(0.5f, 1f), new Vector2(0f, -edge), new Vector2(logo, logo * 158f / 732f));

            float y = edge; // the buttons, bottom up
            void Add(string label, int size, float high, Action open)
            {
                UIKit.Place(UIKit.Primary(menu, label, size, open).rt, new Vector2(0.5f, 0f), new Vector2(0.5f, 0f), new Vector2(0f, y), new Vector2(256f, high));
                y += high + 12f;
            }
            Add("Settings", 19, 50f, () => ShowSettings(menu));
            Add("Records", 19, 50f, ShowRecords);
            Add("Garage", 19, 50f, ShowGarage);
            Add("Play", 23, 60f, ShowMaps);
        }

        void ShowMenu()
        {
            ShowOnly(menu, false);
            gm.Chase.SetMenuFraming(new ChaseCamera.Framing { height = 2.9f, distance = 8.2f, fov = 60f, carScreenY = 0.1f });
        }

        // ------------------------------------------------------------------------------------
        // Choice of map (after Play)

        readonly Text[] mapBest = new Text[Map.All.Length];

        void BuildMaps()
        {
            maps = MakeScreen("Maps");
            Title(maps, "MAPS", ShowMenu);
            var picture = new Vector2(68f, 86f); // of the course, between the text and the arrow
            for (int i = 0; i < Map.All.Length; i++)
            {
                var map = Map.All[i];
                var card = UIKit.Button(maps, "", new Color(0.1f, 0.06f, 0.18f, 0.72f), UIKit.Text, 14, () => Choose(map), UIKit.Rounded);
                card.bg.pixelsPerUnitMultiplier = 0.8f;
                UIKit.Row(card.rt, true, 74f + i * 124f, 112f, 22f);
                var stripe = UIKit.Image(card.rt, "Stripe", UIKit.Accent, UIKit.PillSprite);
                stripe.gameObject.AddComponent<Pill>();
                UIKit.Place(stripe.rectTransform, new Vector2(0f, 0.5f), new Vector2(0f, 0.5f), new Vector2(12f, 0f), new Vector2(5f, 80f));
                var name = UIKit.Label(card.rt, map.name, 24, UIKit.Text, TextAnchor.UpperLeft);
                UIKit.Row(name.rectTransform, true, 16f, 30f, 30f);
                var about = UIKit.Label(card.rt, map.about, 13, UIKit.Muted, TextAnchor.UpperLeft, FontStyle.Normal);
                UIKit.Row(about.rectTransform, true, 50f, 20f, 30f);
                mapBest[i] = UIKit.Label(card.rt, "", 13, UIKit.Accent, TextAnchor.LowerLeft, FontStyle.Normal);
                UIKit.Row(mapBest[i].rectTransform, false, 16f, 20f, 30f);
                UIKit.Place(UIKit.Course(card.rt, map.course, picture), new Vector2(1f, 0.5f), new Vector2(0.5f, 0.5f), new Vector2(-70f, 0f), picture);
                var go = UIKit.Label(card.rt, "\u203a", 34, UIKit.Accent, TextAnchor.MiddleRight, FontStyle.Normal);
                UIKit.Stretch(go.rectTransform, 0f, 0f, 20f, 6f);
            }
        }

        void ShowMaps()
        {
            ShowOnly(maps, false);
            for (int i = 0; i < mapBest.Length; i++)
            {
                long best = SaveSystem.RecordsOf(Map.All[i]).Best;
                mapBest[i].text = best <= 0 ? "No runs yet" : "Best  " + UIKit.Score(best);
            }
        }

        // ------------------------------------------------------------------------------------
        // Loading a map that is not part of the game's start

        Text loadingName, loadingText;
        RectTransform loadingBar, loadingFill;
        UIKit.Btn loadingAgain;
        Map chosen;
        int saidPercent;

        void BuildLoading()
        {
            loading = MakeScreen("Loading");
            Title(loading, "", ShowMaps);
            var middle = new Vector2(0.5f, 0.5f);
            loadingName = UIKit.Label(loading, "", 32, UIKit.Text);
            UIKit.Place(loadingName.rectTransform, middle, middle, new Vector2(0f, 46f), new Vector2(350f, 44f));
            loadingBar = UIKit.Image(loading, "Bar", new Color(1f, 1f, 1f, 0.16f), UIKit.PillSprite).rectTransform;
            loadingBar.gameObject.AddComponent<Pill>();
            UIKit.Place(loadingBar, middle, middle, Vector2.zero, new Vector2(240f, 6f));
            loadingFill = UIKit.Image(loadingBar, "Fill", UIKit.Accent, UIKit.PillSprite).rectTransform;
            loadingFill.gameObject.AddComponent<Pill>();
            loadingFill.anchorMin = Vector2.zero;
            loadingText = UIKit.Label(loading, "", 14, UIKit.Muted, TextAnchor.UpperCenter, FontStyle.Normal);
            UIKit.Place(loadingText.rectTransform, middle, new Vector2(0.5f, 1f), new Vector2(0f, -22f), new Vector2(320f, 40f));
            loadingAgain = UIKit.Primary(loading, "Try again", 19, () => Choose(chosen));
            UIKit.Place(loadingAgain.rt, middle, middle, new Vector2(0f, -100f), new Vector2(220f, 52f));
        }

        /// <summary>Starts a run, or loads what the map needs first.</summary>
        void Choose(Map map)
        {
            chosen = map;
            if (gm.Fetch(map)) { gm.StartRun(map); return; }
            loadingName.text = map.name;
            saidPercent = -1;
            ShowOnly(loading, false);
            ShowLoading();
        }

        /// <summary>How far it is; and once everything is there, off it goes.</summary>
        void ShowLoading()
        {
            var ring = gm.Ring;
            if (ring.Ready) { gm.StartRun(chosen); return; }
            loadingBar.gameObject.SetActive(!ring.Failed);
            loadingAgain.rt.gameObject.SetActive(ring.Failed);
            if (ring.Failed) { loadingText.text = "This map could not be loaded.\nIt needs the internet the first time."; saidPercent = -1; return; }
            int percent = Mathf.RoundToInt(ring.Progress * 100f);
            if (percent == saidPercent) return;
            saidPercent = percent;
            loadingText.text = percent + " %";
            loadingFill.anchorMax = new Vector2(Mathf.Max(ring.Progress, 0.03f), 1f); // no narrower than its round ends
            loadingFill.offsetMin = loadingFill.offsetMax = Vector2.zero;
        }

        // ------------------------------------------------------------------------------------
        // Garage

        Text carName, carInfo, carTagline, lockLabel, paintName, turnHint;
        UIKit.Btn selectBtn;
        readonly List<Image> statFills = new List<Image>();
        RectTransform swatchRow;
        readonly List<UIKit.Btn> swatches = new List<UIKit.Btn>();
        readonly List<Image> swatchRings = new List<Image>();

        void BuildGarage()
        {
            garage = MakeScreen("Garage");
            Title(garage, "GARAGE", CloseGarage);

            // with a single car there is nothing to browse, compare or unlock: just the car and its paints
            float compare = SeveralCars ? 12f : 0f, locked = Array.Exists(CarCatalog.All, c => c.unlockScore > 0) ? 18f : 0f;
            var panel = UIKit.Image(garage, "Panel", UIKit.Panel, UIKit.Rounded);
            panel.pixelsPerUnitMultiplier = 0.85f;
            float high = 256f + compare + locked;
            UIKit.Row(panel.rectTransform, false, 16f, high, 12f);
            var p = panel.rectTransform;
            TouchZones.Block(p); // every other place on the screen turns the car
            turnHint = UIKit.Label(garage, "Drag to turn  \u00b7  pinch to zoom", 13, UIKit.Muted, TextAnchor.MiddleCenter, FontStyle.Normal);
            UIKit.Row(turnHint.rectTransform, false, 16f + high + 12f, 20f, 16f);

            var prev = UIKit.Ghost(p, "\u2039", 28, () => BrowseCar(-1));
            UIKit.Place(prev.rt, new Vector2(0f, 1f), new Vector2(0f, 1f), new Vector2(12f, -14f), new Vector2(50f, 50f));
            var next = UIKit.Ghost(p, "\u203a", 28, () => BrowseCar(1));
            UIKit.Place(next.rt, new Vector2(1f, 1f), new Vector2(1f, 1f), new Vector2(-12f, -14f), new Vector2(50f, 50f));
            carName = UIKit.Label(p, "", 24, UIKit.Text, TextAnchor.MiddleCenter);
            UIKit.Row(carName.rectTransform, true, 14f, 30f, 70f);
            carInfo = UIKit.Label(p, "", 12, UIKit.Accent, TextAnchor.MiddleCenter);
            UIKit.Row(carInfo.rectTransform, true, 44f, 18f, 70f);
            carTagline = UIKit.Label(p, "", 13, UIKit.Muted, TextAnchor.MiddleCenter, FontStyle.Italic);
            UIKit.Row(carTagline.rectTransform, true, SeveralCars ? 63f : 72f, 20f, 16f);

            prev.rt.gameObject.SetActive(SeveralCars);
            next.rt.gameObject.SetActive(SeveralCars);
            // four short bars side by side
            string[] stats = { "TOP SPEED", "POWER", "GRIP", "DRIFT" };
            var compared = UIKit.Node(p, "Stats");
            UIKit.Row(compared, true, 90f, 24f, 16f);
            for (int i = 0; i < (SeveralCars ? stats.Length : 0); i++)
            {
                var l = UIKit.Label(compared, stats[i], 10, UIKit.Muted, TextAnchor.UpperCenter);
                l.rectTransform.anchorMin = new Vector2(i / 4f, 0f); l.rectTransform.anchorMax = new Vector2((i + 1) / 4f, 1f);
                l.rectTransform.offsetMin = l.rectTransform.offsetMax = Vector2.zero;
                var bar = UIKit.Image(compared, "Bar", new Color(1f, 1f, 1f, 0.12f), UIKit.Rounded);
                bar.pixelsPerUnitMultiplier = 8f;
                var br = bar.rectTransform;
                br.anchorMin = new Vector2(i / 4f, 0f); br.anchorMax = new Vector2((i + 1) / 4f, 0f);
                br.offsetMin = new Vector2(8f, 2f); br.offsetMax = new Vector2(-8f, 8f);
                var fill = UIKit.Image(br, "Fill", UIKit.Accent, UIKit.Rounded);
                fill.pixelsPerUnitMultiplier = 8f;
                fill.rectTransform.anchorMin = Vector2.zero; fill.rectTransform.anchorMax = new Vector2(0.5f, 1f);
                fill.rectTransform.offsetMin = fill.rectTransform.offsetMax = Vector2.zero;
                statFills.Add(fill);
            }

            paintName = UIKit.Label(p, "", 12, UIKit.Muted, TextAnchor.MiddleCenter);
            UIKit.Row(paintName.rectTransform, true, 108f + compare, 18f, 16f); // 120 with several cars
            swatchRow = UIKit.Node(p, "Swatches");
            UIKit.Row(swatchRow, true, 130f + compare, 44f, 16f);

            lockLabel = UIKit.Label(p, "", 12, UIKit.Muted, TextAnchor.MiddleCenter);
            UIKit.Row(lockLabel.rectTransform, false, 78f, 18f, 16f);
            selectBtn = UIKit.Primary(p, "Done", 20, CloseGarage); // the car on show is the one to drive
            UIKit.Row(selectBtn.rt, false, 14f, 58f, 16f);
        }

        static bool SeveralCars => CarCatalog.All.Length > 1;

        void ShowGarage()
        {
            ShowOnly(garage, false);
            gm.OpenGarage();
            RefreshGarage();
        }

        void Update()
        {
            if (loading.gameObject.activeSelf) ShowLoading();
            if (!garage.gameObject.activeSelf) return;
            // how the car is turned is only explained until somebody has done it
            var c = turnHint.color;
            c.a = Mathf.MoveTowards(c.a, gm.GarageKnown ? 0f : 1f, Time.unscaledDeltaTime * 2.5f);
            turnHint.color = c;
        }

        void CloseGarage()
        {
            gm.ConfirmCar(); // a locked car on show reverts to the chosen one
            gm.CloseGarage();
            ShowMenu();
        }

        void BrowseCar(int dir)
        {
            gm.PreviewCar(gm.CarIndex + dir);
            RefreshGarage();
        }

        void RefreshGarage()
        {
            var e = CarCatalog.Get(gm.CarIndex);
            carName.text = e.displayName;
            carInfo.text = e.category.ToUpperInvariant() + "  \u00b7  " + e.drivetrain;
            carTagline.text = e.tagline;

            // stats, compared with the best in the garage
            if (SeveralCars) ShowStats(e);

            // paint swatches
            while (swatches.Count < e.paints.Length)
            {
                int index = swatches.Count;
                var ring = UIKit.Image(swatchRow, "Ring", Color.white, UIKit.Circle);
                var b = UIKit.Button(swatchRow, "", Color.white, Color.white, 10, () => { gm.SetPaint(index); RefreshGarage(); }, UIKit.Circle);
                swatches.Add(b); swatchRings.Add(ring);
            }
            int n = e.paints.Length;
            float spacing = 46f, x0 = -(n - 1) * spacing * 0.5f;
            for (int i = 0; i < swatches.Count; i++)
            {
                bool on = i < n;
                swatches[i].rt.gameObject.SetActive(on);
                swatchRings[i].gameObject.SetActive(on && i == gm.PaintIndex);
                if (!on) continue;
                UIKit.Place(swatches[i].rt, new Vector2(0.5f, 0.5f), new Vector2(0.5f, 0.5f), new Vector2(x0 + i * spacing, 0f), new Vector2(34f, 34f));
                UIKit.Place(swatchRings[i].rectTransform, new Vector2(0.5f, 0.5f), new Vector2(0.5f, 0.5f), new Vector2(x0 + i * spacing, 0f), new Vector2(42f, 42f));
                var col = e.paints[i].color; col.a = 1f;
                swatches[i].bg.color = col;
            }
            paintName.text = n > 0 ? e.paints[gm.PaintIndex % n].name.ToUpperInvariant() : "";
            if (!SeveralCars) return;

            bool unlocked = SaveSystem.IsUnlocked(e);
            selectBtn.button.interactable = unlocked;
            selectBtn.label.text = unlocked ? "Done" : "Locked";
            lockLabel.text = unlocked ? "" : "Score " + UIKit.Score(e.unlockScore) + " in one run to unlock  ·  your best " + UIKit.Score(SaveSystem.Best);
        }

        void ShowStats(CarEntry e)
        {
            float[] vals = Stats(e), best = new float[vals.Length];
            foreach (var c in CarCatalog.All)
            {
                var v = Stats(c);
                for (int i = 0; i < v.Length; i++) best[i] = Mathf.Max(best[i], v[i]);
            }
            for (int i = 0; i < vals.Length; i++)
            {
                // 90% of the best car's value fills 77% of the bar, or small differences could not be seen
                statFills[i].rectTransform.anchorMax = new Vector2(Mathf.Pow(vals[i] / best[i], 2.5f), 1f);
                statFills[i].rectTransform.offsetMax = Vector2.zero;
            }
        }

        static float[] Stats(CarEntry c)
        {
            var p = c.physics.WithGameTune();
            return new[]
            {
                p.topSpeed,
                p.thrust,
                p.baseGrip + p.slideGrip,
                p.turnRate / (p.baseGrip + p.slideGrip), // how readily it goes sideways
            };
        }

        // ------------------------------------------------------------------------------------
        // Settings

        class SettingRow { public Text value; public Func<string> get; }
        readonly List<SettingRow> settingRows = new List<SettingRow>();
        int resetTaps;

        void BuildSettings()
        {
            settings = MakeScreen("Settings");
            Title(settings, "SETTINGS", CloseSettings);
            var s = SaveSystem.Data.settings;
            float y = 66f;
            string[] onOff = { "Off", "On" };
            AddSetting("Music", ref y, () => new[] { "Off", "Quiet", "Full" }[s.music], () => s.music = (s.music + 1) % 3);
            AddSetting("Sound", ref y, () => new[] { "Off", "Quiet", "Full" }[s.sound], () => s.sound = (s.sound + 1) % 3);
            AddSetting("Steering slider", ref y, () => new[] { "Follows thumb", "Fixed centre" }[s.steerMode], () => s.steerMode = (s.steerMode + 1) % 2);
            AddSetting("Steering sensitivity", ref y, () => new[] { "Low", "Medium", "High" }[s.sensitivity], () => s.sensitivity = (s.sensitivity + 1) % 3);
            AddSetting("Invert steering", ref y, () => onOff[s.invertSteering ? 1 : 0], () => s.invertSteering = !s.invertSteering);
            AddSetting("Pull down to brake", ref y, () => onOff[s.pedals ? 1 : 0], () => s.pedals = !s.pedals);
            AddSetting("Ghost car", ref y, () => onOff[s.ghost ? 1 : 0], () => s.ghost = !s.ghost);
            AddSetting("Camera", ref y, () => new[] { "Close", "Regular", "Far" }[s.camera], () => s.camera = (s.camera + 1) % 3);
            AddSetting("Graphics", ref y, () => new[] { "Low", "Balanced", "High" }[s.quality], () => s.quality = (s.quality + 1) % 3);
            AddSetting("Show FPS", ref y, () => onOff[s.showFps ? 1 : 0], () => s.showFps = !s.showFps);
            AddSetting("Developer overlay", ref y, () => onOff[s.devOverlay ? 1 : 0], () => s.devOverlay = !s.devOverlay);
            AddSetting("Records", ref y, () => resetTaps == 0 ? "Reset" : resetTaps == 1 ? "Tap to confirm" : "Cleared", () =>
            {
                resetTaps++;
                if (resetTaps == 2) SaveSystem.ResetRecords();
                if (resetTaps > 2) resetTaps = 0;
            });
            AddSetting("Credits", ref y, () => "Show", () => ShowOnly(credits, returnTo == pause));

            var help = UIKit.Label(settings,
                "STEER  Slide a thumb sideways on the lower screen: the further from the centre, the faster the car turns.\n" +
                "BRAKE  The car keeps its foot down by itself. Pull the thumb down a little to come off the gas, further to brake. " +
                "A deep drift slows it too.\n" +
                "SCORE  Points count up while you drift, times the multiplier, which climbs the longer you keep going. " +
                "Scraping along a wall loses the drift. A crash ends the run.\n" +
                "GHOST  Your best run on the map goes along as a see-through car.",
                11, UIKit.Muted, TextAnchor.UpperLeft, FontStyle.Italic);
            help.fontStyle = FontStyle.Normal;
            help.lineSpacing = 1.1f;
            UIKit.Row(help.rectTransform, true, y + 8f, 104f, 24f);
        }

        /// <summary>Who made what the game is built from. Their licences ask for this, so it has to be readable on every phone.</summary>
        void BuildCredits()
        {
            credits = MakeScreen("Credits");
            Title(credits, "CREDITS", () => ShowOnly(settings, returnTo == pause));
            string sounds = string.Join("\n", Array.ConvertAll(EngineProfile.All, x => x.engine.credits));
            var text = UIKit.Label(credits, (gm.MapNotes + "\n" + sounds + "\n" + MusicPlayer.Credits).Replace("\n", "\n\n"), 13, UIKit.Muted, TextAnchor.UpperLeft, FontStyle.Normal);
            text.lineSpacing = 1.1f;
            UIKit.Row(text.rectTransform, true, 74f, 560f, 24f);
        }

        void AddSetting(string label, ref float y, Func<string> get, Action cycle)
        {
            var bg = UIKit.Image(settings, "Row", new Color(1f, 1f, 1f, 0.06f), UIKit.PillSprite);
            bg.gameObject.AddComponent<Pill>();
            UIKit.Row(bg.rectTransform, true, y, 40f, 16f);
            var l = UIKit.Label(bg.rectTransform, label, 15, UIKit.Text, TextAnchor.MiddleLeft, FontStyle.Normal);
            UIKit.Stretch(l.rectTransform, 20f, 0f, 150f, 0f);
            var row = new SettingRow { get = get };
            var b = UIKit.Button(bg.rectTransform, get(), new Color(UIKit.Accent.r, UIKit.Accent.g, UIKit.Accent.b, 0.22f), UIKit.Text, 14, null);
            UIKit.Place(b.rt, new Vector2(1f, 0.5f), new Vector2(1f, 0.5f), new Vector2(-4f, 0f), new Vector2(140f, 32f));
            row.value = b.label;
            b.button.onClick.AddListener(() =>
            {
                cycle();
                SaveSystem.Save();
                gm.ApplySettings();
                foreach (var r in settingRows) r.value.text = r.get();
            });
            settingRows.Add(row);
            y += 44f;
        }

        void ShowSettings(RectTransform from)
        {
            returnTo = from;
            resetTaps = 0;
            foreach (var r in settingRows) r.value.text = r.get();
            ShowOnly(settings, from == pause);
        }

        void CloseSettings()
        {
            if (returnTo == pause) ShowOnly(pause, true);
            else ShowMenu();
        }

        // ------------------------------------------------------------------------------------
        // Records

        Text recordsHeader;
        readonly List<(Map map, UIKit.Btn tab)> recordTabs = new List<(Map, UIKit.Btn)>();
        Map recordsOf = Map.Town;
        readonly List<Text[]> recordRows = new List<Text[]>();

        void BuildRecords()
        {
            records = MakeScreen("Records");
            Title(records, "RECORDS", ShowMenu);
            var tabs = Map.All;
            var bar = UIKit.Node(records, "Tabs");
            UIKit.Row(bar, true, 66f, 38f, 16f);
            for (int i = 0; i < tabs.Length; i++)
            {
                var map = tabs[i];
                var tab = UIKit.Button(bar, map.name, UIKit.Accent, UIKit.Text, 15, () => ShowRecords(map));
                tab.rt.anchorMin = new Vector2((float)i / tabs.Length, 0f); tab.rt.anchorMax = new Vector2((i + 1f) / tabs.Length, 1f);
                tab.rt.offsetMin = new Vector2(i == 0 ? 0f : 4f, 0f); tab.rt.offsetMax = new Vector2(i == tabs.Length - 1 ? 0f : -4f, 0f);
                recordTabs.Add((map, tab));
            }
            recordsHeader = UIKit.Label(records, "", 13, UIKit.Muted, TextAnchor.MiddleCenter);
            UIKit.Row(recordsHeader.rectTransform, true, 112f, 22f);

            for (int i = 0; i < SaveSystem.MaxEntries; i++)
            {
                var bg = UIKit.Image(records, "Row", new Color(1f, 1f, 1f, i % 2 == 0 ? 0.07f : 0.04f), UIKit.PillSprite);
                bg.gameObject.AddComponent<Pill>();
                UIKit.Row(bg.rectTransform, true, 142f + i * 46f, 42f, 16f);
                var r = bg.rectTransform;
                var rank = UIKit.Label(r, "", 16, UIKit.Accent, TextAnchor.MiddleLeft);
                UIKit.Stretch(rank.rectTransform, 20f, 0f, 0f, 0f);
                var score = UIKit.Label(r, "", 18, UIKit.Text, TextAnchor.MiddleLeft);
                UIKit.Stretch(score.rectTransform, 54f, 0f, 0f, 0f);
                var car = UIKit.Label(r, "", 11, UIKit.Muted, TextAnchor.UpperRight, FontStyle.Bold);
                UIKit.Stretch(car.rectTransform, 0f, 0f, 22f, 7f);
                var detail = UIKit.Label(r, "", 11, UIKit.Muted, TextAnchor.LowerRight, FontStyle.Normal);
                UIKit.Stretch(detail.rectTransform, 0f, 7f, 22f, 0f);
                recordRows.Add(new[] { rank, score, car, detail });
            }
        }

        void ShowRecords() => ShowRecords(recordsOf);

        void ShowRecords(Map map)
        {
            recordsOf = map;
            ShowOnly(records, false);
            foreach (var (of, tab) in recordTabs)
            {
                tab.bg.color = of == map ? UIKit.Accent : new Color(1f, 1f, 1f, 0.1f);
                tab.label.color = of == map ? UIKit.Text : UIKit.Muted;
            }
            var rec = SaveSystem.RecordsOf(map);
            recordsHeader.text = rec.entries.Count == 0 ? "No runs yet. Go drift!" : rec.runs == 1 ? "1 run" : rec.runs + " runs";
            for (int i = 0; i < recordRows.Count; i++)
            {
                var row = recordRows[i];
                bool has = i < rec.entries.Count;
                row[0].transform.parent.gameObject.SetActive(has);
                if (!has) continue;
                var e = rec.entries[i];
                row[0].text = (i + 1).ToString();
                row[1].text = UIKit.Score(e.score);
                row[2].text = (e.car ?? "").ToUpperInvariant();
                row[3].text = UIKit.Km(e.distance) + "  ·  \u00d7" + e.bestMult + "  ·  " + e.date;
            }
        }

        // ------------------------------------------------------------------------------------
        // Pause

        void BuildPause()
        {
            pause = MakeScreen("Pause");
            var t = UIKit.Label(pause, "PAUSED", 48, UIKit.Accent, TextAnchor.MiddleCenter, FontStyle.Bold);
            UIKit.Place(t.rectTransform, new Vector2(0.5f, 0.5f), new Vector2(0.5f, 0.5f), new Vector2(0f, 180f), new Vector2(340f, 60f));
            string[] labels = { "Resume", "Restart", "Settings", "Main menu" };
            Action[] actions = { gm.Resume, gm.Restart, () => ShowSettings(pause), gm.QuitToMenu };
            for (int i = 0; i < labels.Length; i++)
            {
                var b = UIKit.Primary(pause, labels[i], i == 0 ? 22 : 19, actions[i]);
                UIKit.Place(b.rt, new Vector2(0.5f, 0.5f), new Vector2(0.5f, 0.5f), new Vector2(0f, 90f - i * 64f), new Vector2(256f, i == 0 ? 58f : 50f));
            }
        }

        // ------------------------------------------------------------------------------------
        // Results

        Text resReason, resScore, resBest, resRank, resUnlock;
        readonly List<Text[]> resStats = new List<Text[]>();

        void BuildResults()
        {
            results = MakeScreen("Results");
            var panelImg = UIKit.Image(results, "Panel", new Color(0.1f, 0.06f, 0.18f, 0.55f), UIKit.Rounded);
            panelImg.pixelsPerUnitMultiplier = 0.8f;
            var panel = panelImg.rectTransform;
            UIKit.Place(panel, new Vector2(0.5f, 0.5f), new Vector2(0.5f, 0.5f), new Vector2(0f, 30f), new Vector2(350f, 500f));
            var header = UIKit.Label(panel, UIKit.Spaced("RUN OVER", 3), 21, UIKit.Accent, TextAnchor.MiddleCenter, FontStyle.Italic);
            header.fontStyle = FontStyle.Normal;
            UIKit.Row(header.rectTransform, true, 18f, 28f);
            resReason = UIKit.Label(panel, "", 12, UIKit.Muted, TextAnchor.MiddleCenter);
            UIKit.Row(resReason.rectTransform, true, 46f, 18f);
            resScore = UIKit.Label(panel, "", 54, UIKit.Text, TextAnchor.MiddleCenter, FontStyle.Bold);
            UIKit.Row(resScore.rectTransform, true, 72f, 64f);
            resBest = UIKit.Label(panel, "", 15, UIKit.Accent, TextAnchor.MiddleCenter);
            UIKit.Row(resBest.rectTransform, true, 138f, 22f);
            resRank = UIKit.Label(panel, "", 12, UIKit.Muted, TextAnchor.MiddleCenter);
            UIKit.Row(resRank.rectTransform, true, 162f, 18f);

            for (int i = 0; i < 6; i++)
            {
                int col = i % 2, row = i / 2;
                var cell = UIKit.Image(panel, "Stat", new Color(1f, 1f, 1f, 0.06f), UIKit.Rounded).rectTransform;
                UIKit.Place(cell, new Vector2(col == 0 ? 0f : 1f, 1f), new Vector2(col == 0 ? 0f : 1f, 1f),
                    new Vector2(col == 0 ? 16f : -16f, -194f - row * 62f), new Vector2(153f, 54f));
                var v = UIKit.Label(cell, "", 18, UIKit.Text, TextAnchor.UpperLeft);
                UIKit.Stretch(v.rectTransform, 12f, 0f, 8f, 8f);
                var l = UIKit.Label(cell, "", 10, UIKit.Muted, TextAnchor.LowerLeft);
                UIKit.Stretch(l.rectTransform, 12f, 8f, 8f, 0f);
                resStats.Add(new[] { v, l });
            }
            resUnlock = UIKit.Label(panel, "", 13, UIKit.Good, TextAnchor.MiddleCenter);
            UIKit.Row(resUnlock.rectTransform, false, 100f, 34f);

            var retry = UIKit.Primary(panel, "Retry", 21, gm.Restart);
            UIKit.Place(retry.rt, new Vector2(1f, 0f), new Vector2(1f, 0f), new Vector2(-16f, 16f), new Vector2(190f, 60f));
            var menuBtn = UIKit.Ghost(panel, "Menu", 18, gm.QuitToMenu);
            UIKit.Place(menuBtn.rt, new Vector2(0f, 0f), new Vector2(0f, 0f), new Vector2(16f, 16f), new Vector2(118f, 60f));
        }

        void ShowResults(RunResult r)
        {
            ShowOnly(results, true);
            if (r == null) return;
            resReason.text = r.map.ToUpperInvariant() + "  \u00b7  " + r.reason;
            recordsOf = gm.map; // the records open with the map that was driven last
            resScore.text = UIKit.Score(r.score);
            bool newBest = r.rank == 1 && r.score > r.previousBest;
            resBest.text = newBest ? "NEW BEST!" : r.score == 0 && r.previousBest == 0 ? "Drift through corners to score" : "BEST " + UIKit.Score(Math.Max(r.previousBest, r.score));
            resBest.color = newBest ? UIKit.Accent : UIKit.Muted;
            resRank.text = r.rank > 1 ? "#" + r.rank + " in your records" : r.rank == 1 && !newBest ? "Equals your best" : "";

            var cells = new List<(string v, string l)>
            {
                (UIKit.Km(r.distance), "DISTANCE"),
                (r.drifts.ToString(), "DRIFTS"),
                (r.longestDrift.ToString("0.0", System.Globalization.CultureInfo.InvariantCulture) + " s", "LONGEST DRIFT"),
                ("\u00d7" + r.bestMult, "BEST MULTIPLIER"),
                (Mathf.RoundToInt(r.topSpeed * 3.6f) + " km/h", "TOP SPEED"),
                (UIKit.Time(r.time), "TIME"),
            };
            for (int i = 0; i < resStats.Count; i++) { resStats[i][0].text = cells[i].v; resStats[i][1].text = cells[i].l; }
            resUnlock.text = r.unlocked != null ? "NEW CAR UNLOCKED: " + r.unlocked.ToUpperInvariant() : "";
        }
    }
}
