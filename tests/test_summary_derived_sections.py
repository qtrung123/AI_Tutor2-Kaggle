"""Summary output: the model's Markdown notes -> the stored sections the API and frontend already use."""
import json
import shutil
import unittest

from backend.summary_document import merge_sections, parse_notes, rename_repeated_headings, repeated_headings, stored_sections
from test_summary_generic_topic_ui import render, texts

REPLY = """Here are the notes:

# Document Overview
The lecture defines sorting
and analyzes it.

## 1. Insertion Sort
Insertion sort grows a **sorted prefix**.
It is stable.
- Takes `O(n^2)` time
  in the worst case
- Uses a**b only as an example

### Steps
1. Take the next item
2. Shift larger items

| Case | Time |
|------|:----:|
| Best | n |
| Worst | n^2 | extra |

**Merge Sort**
Merge sort splits the list.

## Empty Heading

# Key Takeaways
- Sorting orders items.
- Merge sort divides.
- Stability keeps ties in order.
- Merge sort divides.
"""


class ParseNotesTests(unittest.TestCase):
    def test_full_reply_becomes_overview_sections_and_takeaways(self):
        notes = parse_notes(REPLY)
        self.assertEqual(notes["overview"], "The lecture defines sorting and analyzes it.")
        self.assertEqual(notes["takeaways"], ["Sorting orders items.", "Merge sort divides.", "Stability keeps ties in order."])
        [insertion] = stored_sections(merge_sections(notes["sections"]))   # the bold line is its last subheading
        self.assertEqual((insertion["topic_id"], insertion["topic_name"], insertion["overview"]),
                         ("section_1", "1. Insertion Sort", "Insertion sort grows a sorted prefix. It is stable."))
        self.assertEqual([(item["subtopic_name"], item["content"]) for item in insertion["subsections"]], [
            ("", {"type": "bullets", "items": ["Takes O(n^2) time in the worst case", "Uses a**b only as an example"]}),
            ("Steps", {"type": "bullets", "items": ["1. Take the next item", "2. Shift larger items"]}),
            ("", {"type": "table", "headers": ["Case", "Time"], "rows": [["Best", "n"], ["Worst", "n^2 extra"]]}),
            ("Merge Sort", {"type": "paragraph", "text": "Merge sort splits the list."}),
        ])

    def test_outer_fence_container_heading_and_shifted_levels(self):
        notes = parse_notes("```markdown\n# Document Overview\nBig picture.\n## Main Sections\n### Paging\nFrames.\n"
                            "### Segmentation\nSegments.\n## Key Takeaways\n1. One\n2. Two\n3. Three\n```")
        self.assertEqual([section["heading"] for section in notes["sections"]], ["Paging", "Segmentation"])
        self.assertEqual(notes["takeaways"], ["One", "Two", "Three"])

    def test_comment_lines_inside_a_code_fence_are_not_headings(self):
        notes = parse_notes("## Loop\nIt counts.\n```python\n# O(n)\nfor k in range(n):\n```\n## Result\nDone.")
        self.assertEqual([section["heading"] for section in notes["sections"]], ["Loop", "Result"])

    def test_unusable_replies_have_no_sections(self):
        for reply in ("", "I cannot help with that.", "## Only a heading", "# Document Overview\nText."):
            with self.subTest(reply=reply):
                self.assertEqual(parse_notes(reply)["sections"], [])

    def test_a_section_cut_by_a_part_boundary_is_joined_and_repeats_are_dropped(self):
        first = parse_notes("## Paging\nPages map to physical frames.\n- The page table stores the mapping.")["sections"]
        second = parse_notes("## paging\n- The page table stores the mapping.\n- A TLB caches recent translations.\n"
                             "## Swapping\nIdle pages move to disk.")["sections"]
        stored = stored_sections(merge_sections(first + second, {len(first)}))
        self.assertEqual([item["topic_name"] for item in stored], ["Paging", "Swapping"])
        self.assertEqual([item["content"]["items"] for item in stored[0]["subsections"]],
                         [["The page table stores the mapping."], ["A TLB caches recent translations."]])
        self.assertEqual(len({item["subtopic_id"] for item in stored[0]["subsections"]}), 2)
        json.dumps(stored)


class LooseMarkdownTests(unittest.TestCase):
    """Layout slips of a small model must not lose the overview, the takeaways or a fact."""
    TAIL = "\n## Problem\nA relation.\n"

    def test_title_before_the_overview_and_numbered_special_headings(self):
        for reply in ("# Intro to Algorithms\n## Document Overview\nBig." + self.TAIL + "## Key Takeaways\n- a\n- b\n- c",
                      "# 1. Document Overview\nBig." + self.TAIL + "# 5. **Key Takeaways:**\n- a\n- b\n- c"):
            with self.subTest(reply=reply):
                notes = parse_notes(reply)
                self.assertEqual((notes["overview"], notes["takeaways"]), ("Big.", ["a", "b", "c"]))
                self.assertEqual([section["heading"] for section in notes["sections"]], ["Problem"])

    def test_titled_takeaways_stay_takeaways(self):
        notes = parse_notes("# Document Overview\nBig." + self.TAIL + "# Key Takeaways\n**First**\nOne.\n### Second\nTwo.")
        self.assertEqual(notes["takeaways"], ["First: One.", "Second: Two."])
        self.assertEqual(len(stored_sections(merge_sections(notes["sections"]))[0]["subsections"]), 0)

    def test_bold_lines_used_as_every_heading(self):
        notes = parse_notes("**Document Overview**\nBig.\n**Problem**\nA relation.\n**Key Takeaways**\n- a\n- b\n- c")
        self.assertEqual((notes["overview"], notes["takeaways"]), ("Big.", ["a", "b", "c"]))
        self.assertEqual([section["heading"] for section in notes["sections"]], ["Problem"])

    def test_copied_layout_example_is_removed_from_the_heading(self):
        notes = parse_notes("## Heading of the first main section: Problem\nA relation.\n## Heading of the next main section\nMore.")
        self.assertEqual([section["heading"] for section in notes["sections"]], ["Problem", ""])   # "" is refused by the service

    def test_formulas_keep_their_symbols(self):
        notes = parse_notes("## Graphs\n|V| is the number of vertices.\n\nRuns in \\( O(n^2) \\) with my\\_var, a*b and __init__.")
        self.assertEqual([block["text"] for block in notes["sections"][0]["groups"][0][1]],
                         ["|V| is the number of vertices.", "Runs in O(n^2) with my_var, a*b and __init__."])

    def test_the_same_fact_under_two_headings_is_kept_twice(self):
        fact = "- The worst case time is O(n log n).\n"
        stored = stored_sections(merge_sections(parse_notes(f"## Merge Sort\n{fact}## Heap Sort\n{fact}{fact}")["sections"]))
        self.assertEqual([item["subsections"][0]["content"]["items"] for item in stored],
                         [["The worst case time is O(n log n)."]] * 2)


class RepeatedHeadingTests(unittest.TestCase):
    @staticmethod
    def assemble(reply):
        sections, renamed = rename_repeated_headings(parse_notes(reply)["sections"])
        return merge_sections(sections), renamed

    @staticmethod
    def facts(sections):
        return [line for section in sections for _name, blocks in section["groups"] for block in blocks
                for line in (block["items"] if block["type"] == "bullets" else [block["text"]])]

    def test_non_adjacent_repeats_are_named_after_their_own_content(self):
        reply = ("## Introduction to Biology\nLiving things share common traits.\n"
                 "## Cells\nCells are the unit of life.\n"
                 "## 2. introduction to  biology\nNatural selection is a process that favours useful traits.\n"
                 "- Natural selection acts on inherited variation.\n"
                 "## Tissues\nTissues group cells.\n"
                 "## Introduction to Biology\n### Energy Flow in Food Webs\nProducers feed consumers.\n- Most energy is lost as heat.")
        sections, renamed = self.assemble(reply)
        self.assertEqual([section["heading"] for section in sections],
                         ["Introduction to Biology", "Cells", "Natural selection", "Tissues", "Energy Flow in Food Webs"])
        self.assertEqual([new for _old, new in renamed], ["Natural selection", "Energy Flow in Food Webs"])
        self.assertEqual(self.facts(sections), self.facts(parse_notes(reply)["sections"]))   # every fact, same order
        self.assertEqual(sections[-1]["groups"][0][0], "")   # the promoted subheading is not repeated
        self.assertEqual(repeated_headings(sections), [])

    def test_distinct_content_without_a_clear_subject_keeps_its_heading_and_its_facts(self):
        unclear = (
            "It was first used in 1950.\n- Costs fell quickly.",                              # no subject
            "Contract law is one branch.\n- Torts cover harm.\n- Crimes are prosecuted.",      # mentioned once only
            "### Example\nA buyer pays first.",                                               # generic subheading
            "### Torts\nHarm is compensated.\n### Crimes\nThe state prosecutes.",              # two subjects
            "Law is a system of rules.\n- Law is enforced by courts.",                         # says no more than the heading
        )
        for content in unclear:
            with self.subTest(content=content):
                reply = f"## Introduction to Law\nRules bind people.\n## Courts\nCourts decide cases.\n## Introduction to Law\n{content}"
                sections, renamed = self.assemble(reply)
                self.assertEqual([section["heading"] for section in sections], ["Introduction to Law", "Courts", "Introduction to Law"])
                self.assertEqual((renamed, repeated_headings(sections)), ([], ["Introduction to Law"]))
                self.assertEqual(self.facts(sections), self.facts(parse_notes(reply)["sections"]))

    def test_the_same_sentence_about_different_subjects_is_kept_under_identical_headings(self):
        reply = ("## Access Time\nArrays store items side by side.\n- Access takes constant time.\n## Memory\nMemory is shared.\n"
                 "## Access Time\nHash tables compute an index.\n- Access takes constant time.")
        sections, _renamed = self.assemble(reply)
        self.assertEqual(self.facts(sections).count("Access takes constant time."), 2)

    def test_adjacent_sections_of_one_reply_are_not_merged_for_their_heading(self):
        sections, _renamed = self.assemble("## Rates\nSome reactions are fast.\n## Rates\nOthers take years.")
        self.assertEqual([(s["heading"], self.facts([s])) for s in sections],
                         [("Rates", ["Some reactions are fast."]), ("Rates", ["Others take years."])])

    def test_only_an_exact_copy_is_left_out(self):
        block = "## Osmosis\nWater crosses the membrane.\n"
        sections, renamed = self.assemble(block + "## Diffusion\nParticles spread.\n" + block)
        self.assertEqual(([section["heading"] for section in sections], renamed), (["Osmosis", "Diffusion"], []))

    def test_a_new_name_never_collides_with_an_existing_heading(self):
        sections, renamed = self.assemble("## Basics\nA.\n## Photosynthesis\nB.\n## Basics\nPhotosynthesis is a reaction.\n- Photosynthesis needs light.")
        self.assertEqual(([section["heading"] for section in sections], renamed), (["Basics", "Photosynthesis", "Basics"], []))

    def test_numbers_that_belong_to_a_name_are_not_outline_numbers(self):
        sections, _renamed = self.assemble("## 2 Phase Commit\nA.\n## 3 Phase Commit\nB.\n## 1.2 Voting\nC.\n## 4. Voting\nD.")
        self.assertEqual(repeated_headings(sections), ["1.2 Voting"])


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class RenderedNotesTests(unittest.TestCase):
    def test_blocks_without_a_subheading_render_no_extra_heading(self):
        notes = parse_notes(REPLY)
        rows = render({"model_id": "m", "topic_summaries": stored_sections(merge_sections(notes["sections"])),
                       "final_summary": {"overview": notes["overview"], "key_takeaways": notes["takeaways"]}})
        self.assertEqual(texts(rows, tag="h3"), ["1. Insertion Sort", "Summary & Key Takeaways"])
        self.assertEqual(texts(rows, tag="h4"), ["Steps", "Merge Sort"])
        self.assertIn("Takes O(n^2) time in the worst case", texts(rows, tag="li"))
        self.assertEqual(texts(rows, tag="th"), ["Case", "Time"])


if __name__ == "__main__":
    unittest.main()
