import json
import re

def open_json():
    with open("data/nba_notes.json", "r", encoding="utf-8") as file:
        data = json.load(file)
        return data

def search_notes(query, notes):
    results = []
    query_words = set(re.findall(r"\w+", query.lower()))
    
    for note in notes: # go through each entry to find the matches in text
        note_text = note["title"] + " " + note["text"]
        note_words = set(re.findall(r"\w+", note_text.lower()))
        shared_words = query_words & note_words
        score = len(shared_words)

        if score > 0:
            results.append((note, score))

    results.sort(key=lambda result: result[1], reverse=True) # sort by score (index 1)
    return results


def main():
    while True:
        query = input("Enter a search term: ").strip()
        notes = open_json()

        while query != "":
            results = search_notes(query, notes)
            if results:
                best_note, best_score = results[0]
                print(f"Score: {best_score}\nText: {best_note["text"]}")
            else:
                print("No note found.")
            
            break

        else: 
            print("Input field cannot be empty")     

if __name__ == "__main__":
    main()

