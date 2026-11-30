from pathlib import Path

path = Path("credibility/label_pair_candidates.py")
code = path.read_text(encoding="utf-8")

placeholder = '''(
    "Prothom Alo-এর সম্পূর্ণ শিরোনাম",
    "ফেনীতে কিশোর গ্যাংবিরোধী অভিযানে আটক ২১, অভিভাবকদের জিম্মায় মুক্ত ১৬",
    0,
    "Different news event; manually reviewed"
),'''

replacement = '''(
    "আঙুলের চোটে নেই অধিনায়ক, ৯ উইকেটের জয় বাংলাদেশের মেয়েদের",
    "ফেনীতে কিশোর গ্যাংবিরোধী অভিযানে আটক ২১, অভিভাবকদের জিম্মায় মুক্ত ১৬",
    0,
    "Different events; manually reviewed"
),
(
    "চট্টগ্রাম চিড়িয়াখানাকে ছয়টি জেব্রা দিয়ে তিনটি বাঘ পেল গাজীপুর সাফারি পার্ক",
    "ফেনীতে কিশোর গ্যাংবিরোধী অভিযানে আটক ২১, অভিভাবকদের জিম্মায় মুক্ত ১৬",
    0,
    "Different events; manually reviewed"
),
(
    "জাহাঙ্গীরনগরের বিশ্ববিদ্যালয়–সংশ্লিষ্ট ৫৪ বীর মুক্তিযোদ্ধাকে সম্মাননা দিল স্মৃতি ৭১",
    "ফেনীতে কিশোর গ্যাংবিরোধী অভিযানে আটক ২১, অভিভাবকদের জিম্মায় মুক্ত ১৬",
    0,
    "Different events; manually reviewed"
),
(
    "হবিগঞ্জ থেকে রংপুরে ৪২ বরযাত্রী, স্বর্ণালংকার নিয়ে বিয়ের সাজে উধাও কনে",
    "ফেনীতে কিশোর গ্যাংবিরোধী অভিযানে আটক ২১, অভিভাবকদের জিম্মায় মুক্ত ১৬",
    0,
    "Different events; manually reviewed"
),'''

if placeholder not in code:
    print("ERROR: Placeholder not found. File unchanged.")
    raise SystemExit(1)

code = code.replace(placeholder, replacement, 1)

# Fix missing space in the Jago headline throughout the file.
code = code.replace("অভিযানেআটক", "অভিযানে আটক")

path.write_text(code, encoding="utf-8")

print("File updated successfully.")
print("Previous labeled pairs preserved.")
print("Four missing pairs added.")
