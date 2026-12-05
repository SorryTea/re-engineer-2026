# Demo – 2 minuty (PL)

Otwórz: `outputs/index.html` (zapas: `demo_backup/gallery/index.html`, obrazy: `demo_backup/003_overlay.jpg`, `012_overlay.jpg`, `007_overlay.jpg`). Działa offline.

**0:00–0:20 – Zadanie**
„Mamy dwa zdjęcia tej samej płytki PCB, zrobione w różnym czasie. Trzeba odróżnić prawdziwą zmianę fizyczną, czyli brakujący albo dodany element lub przewód, od zmiany pozornej: inny kąt kamery, inne oświetlenie, przesłonięcie. Nasz system najpierw wyrównuje zdjęcia, potem porównuje tylko obszar, który da się uczciwie porównać, i zwraca decyzję, maskę zmian i status pewności. Wszystko lokalnie, na CPU, 2–4 sekundy na parę.”

**0:20–0:45 – Para 003 (czysta)**
„Tutaj inny kąt i inne oświetlenie, ale fizycznie nic się nie zmieniło. System mówi: brak zmiany, status ok, maska pusta. To jest najważniejsze: nie panikujemy z powodu światła i perspektywy.”

**0:45–1:10 – Para 012 (zmiana + przesłonięcie)**
„Tu część płytki jest zasłonięta szarym prostokątem. Ten obszar wyłączamy z porównania, nie zgadujemy, co jest pod spodem. Mimo to system wykrywa zmianę, status ok. Czerwone kontury to oznaczone miejsca. Uczciwie: oprócz prawdziwych zmian zaznacza też krawędzie wysokich elementów, bo przy innym kącie przesuwają się przez paralaksę.”

**1:10–1:30 – Para 007 (słabe wyrównanie)**
„Tu dopasowanie zdjęć jest słabsze: mało punktów wspólnych albo duży błąd reprojekcji. System nadal podaje decyzję, ale oznacza ją jako uncertain, żeby człowiek to sprawdził. Wolimy powiedzieć ‘nie jestem pewien’ niż udawać pewność.”

**1:30–2:00 – Liczby i wnioski**
„Na 16 parach publicznych: wyrównanie i maska porównywalności – Na 16 publicznych parach średnie IoU maski porównywalności wyniosło 0,990. Dla pary 007 system oznaczył jednak wyrównanie jako niepewne. Decyzja zmiana/brak zmiany – 12 z 16 poprawnie, F1 0,82. Słabszy punkt to dokładność maski zmian – średnie F1 0,23, głównie przez paralaksę. Następny krok: porównanie z tolerancją przesunięcia i dobór progów na dodatkowych parach z MPI-PCB. Dziękujemy.”
