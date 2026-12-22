import javax.swing.*;

import java.awt.event.*;

public class Main{

 public static void main(String[] args){

 

  JFrame frame = new JFrame("Swing Application");

  // Create a frame object and set its size

  frame.setSize(500, 500);

  

  //need this or will not have a functioning close button

  frame.setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);

  //show the string

  JLabel label = new JLabel("Programming Is Usually Taught By Examples");

  

  //add the label

  frame.getContentPane().add(label);

  // Align the frame in the center of the screen

  frame.setLocationRelativeTo(null);

  // Requited to make it visible on the screen.  

  frame.setVisible(true);

 } 

}
