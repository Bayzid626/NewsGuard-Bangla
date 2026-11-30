from pathlib import Path

path = Path("credibility/label_pair_candidates.py")
code = path.read_text(encoding="utf-8")

start = code.index('df["verification_status"] = "Not verified"')
end = code.index('df.to_csv(OUTPUT_FILE', start)

replacement = '''df["verification_status"] = "Not verified"
df["verification_notes"] = ""

# Four pairs with external corroboration
externally_corroborated = [
    (
        "গাজীপুরে চলন্ত ট্রেনের ইঞ্জিনে আগুন, যাত্রীদের মধ্যে আতঙ্ক",
        "এগারসিন্দুর ট্রেনের ইঞ্জিনে আগুন"
    ),
    (
        "ঘরের বিমে বাবার ঝুলন্ত মরদেহ, পাশে মেঝেতে পড়ে ছিল দুই যমজ মেয়ের লাশ",
        "যমজ কন্যাসন্তানকে হত্যার পর বাবারও আত্মহত্যা"
    ),
    (
        "পঞ্চগড়ে ট্রাকের ধাক্কায় আহত মা-মেয়েসহ তিনজন নিহত, আহত ৫",
        "পঞ্চগড়ে থ্রি হুইলারকে ট্রাকের ধাক্কা, সাংবাদিকের স্ত্রী-কন্যাসহ নিহত ৩"
    ),
    (
        "মজুরি বোর্ড আগে গঠন করলে অস্থিতিশীলতা এড়ানো যেত",
        "মজুরি বোর্ড আগে গঠন করলে অস্থিতিশীলতা এড়ানো যেত: নাজনীন আহমেদ"
    )
]

for pa_title, jago_title in externally_corroborated:
    mask = (
        (df["prothom_alo_title"] == pa_title) &
        (df["jago_title"] == jago_title)
    )
    df.loc[mask, "verification_status"] = "Externally corroborated"
    df.loc[mask, "verification_notes"] = (
        "Supported by external reports; original articles "
        "were not fully accessible for direct comparison"
    )

# Two pairs confirmed through manual headline review
manual_reviewed = [
    (
        "দিল্লি চায় হাসিনাকে ফেরতে সামরিক বিমান পাঠানো হোক, এই খবর নিয়ে প্রশ্নে কিছু বললেন না জয়সোয়াল",
        "শেখ হাসিনা বেনাপোল দিয়ে নাকি আকাশ পথে ফিরবেন? যা বললেন জয়সওয়াল"
    ),
    (
        "যেভাবে কালো রঙের ‘গিয়ার চাকতি’ থেকে বেরিয়ে এল ৫ কোটি টাকার সোনা",
        "চট্টগ্রামে ৫ কোটি টাকার সোনাসহ চোরাকারবারি গ্রেফতার"
    )
]

for pa_title, jago_title in manual_reviewed:
    mask = (
        (df["prothom_alo_title"] == pa_title) &
        (df["jago_title"] == jago_title)
    )
    df.loc[mask, "verification_status"] = "Manual headline review"
    df.loc[mask, "verification_notes"] = (
        "Same event confirmed through manual headline review; "
        "not independently externally corroborated"
    )

'''

code = code[:start] + replacement + code[end:]
path.write_text(code, encoding="utf-8")

print("Verification status section updated successfully.")
