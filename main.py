"""
Spam Call ML - Main entry point for the application
"""

import sys
from src.train import main as train_main
from src.predict import main as predict_main

def show_menu():
    """Display the main menu."""
    print("\n" + "="*50)
    print("    Spam Call ML - Main Menu")
    print("="*50)
    print("1. Train Model")
    print("2. Make Predictions")
    print("3. Exit")
    print("="*50)

def main():
    """Main application entry point."""
    while True:
        show_menu()
        choice = input("Enter your choice (1-3): ").strip()
        
        if choice == "1":
            print("\n[TRAINING MODE]")
            try:
                train_main()
            except Exception as e:
                print(f"Error during training: {e}")
        elif choice == "2":
            print("\n[PREDICTION MODE]")
            try:
                predict_main()
            except Exception as e:
                print(f"Error during prediction: {e}")
        elif choice == "3":
            print("\nExiting... Goodbye!")
            sys.exit(0)
        else:
            print("\nInvalid choice. Please try again.")

if __name__ == "__main__":
    main()
